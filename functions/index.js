const functions = require("firebase-functions");
const admin = require("firebase-admin");
const { getStorage } = require("firebase-admin/storage");
const { DocumentProcessorServiceClient } = require("@google-cloud/documentai").v1;
const { Pinecone } = require("@pinecone-database/pinecone");
const cors = require("cors")({ origin: true });
const { GoogleGenerativeAI } = require("@google/generative-ai");
const { PDFDocument } = require("pdf-lib");
const axios = require("axios");
const { JSDOM } = require("jsdom");

admin.initializeApp();

// --- Configuration ---
const PROJECT_ID = process.env.GCLOUD_PROJECT;
const FUNCTIONS_REGION = "asia-south1";

const DOCUMENT_AI_PROCESSOR_ID = functions.config().documentai.processor_id;
const DOCUMENT_AI_PROCESSOR_LOCATION = functions.config().documentai.processor_location;
const PINECONE_API_KEY = functions.config().pinecone.api_key;
const PINECONE_INDEX_NAME = functions.config().pinecone.index_name;
const HACKRX_AUTH_TOKEN = functions.config().hackrx.auth_token;
const GEMINI_API_KEY = functions.config().gemini.api_key;

// --- Client Initializations ---
const documentAiClient = new DocumentProcessorServiceClient();

const pinecone = new Pinecone({ apiKey: PINECONE_API_KEY });
const pineconeIndex = pinecone.Index(PINECONE_INDEX_NAME);

const genAI = new GoogleGenerativeAI(GEMINI_API_KEY);
const embeddingModel = genAI.getGenerativeModel({ model: "text-embedding-004" });
const generativeModel = genAI.getGenerativeModel({ model: "gemini-1.5-pro" });


// --- HELPER FUNCTIONS ---

async function processPdfBufferToText(pdfBuffer) {
  const processorPath = documentAiClient.processorPath(
    PROJECT_ID,
    DOCUMENT_AI_PROCESSOR_LOCATION,
    DOCUMENT_AI_PROCESSOR_ID,
  );
  const pdfDoc = await PDFDocument.load(pdfBuffer);
  const totalPages = pdfDoc.getPageCount();
  const chunkSize = 15;
  console.log(`Processing PDF with ${totalPages} pages in ${chunkSize}-page chunks.`);

  const processingPromises = [];
  for (let i = 0; i < totalPages; i += chunkSize) {
    const endPage = Math.min(i + chunkSize, totalPages);
    const promise = (async () => {
        const chunkPdf = await PDFDocument.create();
        const copiedPages = await chunkPdf.copyPages(pdfDoc, Array.from({length: endPage - i}, (_, k) => i + k));
        copiedPages.forEach((page) => chunkPdf.addPage(page));
        const chunkPdfBytes = await chunkPdf.save();
        const [result] = await documentAiClient.processDocument({
            name: processorPath,
            rawDocument: { content: Buffer.from(chunkPdfBytes), mimeType: "application/pdf" },
        });
        return result.document.text;
    })();
    processingPromises.push(promise);
  }
  const textSnippets = await Promise.all(processingPromises);
  return textSnippets.join("\n");
}

function processHtmlToText(htmlBuffer) {
  try {
    const html = htmlBuffer.toString();
    const dom = new JSDOM(html);
    const document = dom.window.document;
    document.querySelectorAll('script, style, head, nav, footer, iframe, noscript, header').forEach(el => el.remove());
    const text = document.body.textContent || "";
    return text.replace(/\s\s+/g, ' ').trim();
  } catch (error) {
    console.error("Error processing HTML content with JSDOM:", error);
    throw new Error("Failed to process HTML content.");
  }
}

async function embedAndStoreChunks(textContent, filename, docId) {
  const textChunks = chunkText(textContent);
  const embeddingPromises = textChunks.map(chunk => embeddingModel.embedContent(chunk));
  const embeddingResults = await Promise.all(embeddingPromises);

  const vectorsToUpsert = embeddingResults.map((result, i) => ({
      id: `${docId}-chunk-${i}`,
      values: result.embedding.values,
      metadata: { documentId: docId, filename: filename, chunkIndex: i, fullChunkText: textChunks[i] },
  }));

  if (vectorsToUpsert.length > 0) {
    const batchSize = 100;
    const upsertPromises = [];
    for (let i = 0; i < vectorsToUpsert.length; i += batchSize) {
        const batch = vectorsToUpsert.slice(i, i + batchSize);
        upsertPromises.push(pineconeIndex.upsert(batch));
    }
    await Promise.all(upsertPromises);
    console.log(`Successfully upserted all chunks for docId: ${docId}.`);
  }
}

async function expandQuery(question) {
    try {
        const prompt = `Generate 3 alternative, more technical versions of the following question for a semantic search against a legal or policy document. Return only a JSON array of strings.
        
        Original Question: "${question}"
        
        JSON Array:`;
        
        const result = await generativeModel.generateContent(prompt);
        const responseText = result.response.text();
        const cleanedText = responseText.replace(/```json/g, '').replace(/```/g, '').trim();
        const variations = JSON.parse(cleanedText);
        return [question, ...variations];
    } catch (error) {
        console.error("Query expansion failed, using original question only.", error);
        return [question];
    }
}

async function getAnswerForQuestion(question, docId = null) {
    try {
        console.log(`--- Processing Question: "${question}" ---`);
        const expandedQueries = await expandQuery(question);
        console.log("Expanded Queries:", expandedQueries);

        const embeddingPromises = expandedQueries.map(q => embeddingModel.embedContent(q));
        const embeddingResults = await Promise.all(embeddingPromises);

        const queryPromises = embeddingResults.map(embeddingResult => {
            const queryRequest = {
                vector: embeddingResult.embedding.values,
                topK: 3,
                includeMetadata: true,
            };
            if (docId) {
                queryRequest.filter = { documentId: { "$eq": docId } };
            }
            return pineconeIndex.query(queryRequest);
        });

        const queryResults = await Promise.all(queryPromises);

        const uniqueChunks = {};
        for (const result of queryResults) {
            for (const match of result.matches) {
                uniqueChunks[match.id] = match.metadata.fullChunkText;
            }
        }
        
        const context = Object.values(uniqueChunks).join("\n---\n");
        console.log("Retrieved Context:", context);
        
        const prompt = `## ROLE
You are an AI system designed for high-precision Question Answering over legal and policy documents.

## INSTRUCTIONS
1.  Your primary function is to answer the user's QUESTION with extreme precision, using ONLY the provided CONTEXT.
2.  Quote directly from the context whenever possible to support your answer.
3.  If a direct answer is not explicitly stated, derive the most logical answer based on the available information in the CONTEXT.
4.  DO NOT use any information outside of the provided CONTEXT.
5.  DO NOT add conversational filler or introductory phrases. Be direct and factual.

## CONTEXT
---
${context}
---

## QUESTION
${question}

## PRECISE ANSWER
`;

        const result = await generativeModel.generateContent(prompt);
        const answerText = result.response.text();
        console.log("Generated Answer:", answerText);
        return answerText;
    } catch (ragError) {
        console.error(`Error during RAG for question "${question}":`, ragError);
        return `Error: Could not process question.`;
    }
}


// --- Main Cloud Function ---

exports.hackrxRun = functions.runWith({ timeoutSeconds: 540, memory: "2GB" }).region(FUNCTIONS_REGION).https.onRequest((req, res) => {
  cors(req, res, async () => {
    if (req.method !== "POST") {
      return res.status(405).json({ error: "Method Not Allowed" });
    }
    const authHeader = req.headers.authorization;
    if (!authHeader || !authHeader.startsWith("Bearer ") || authHeader.split(" ")[1] !== HACKRX_AUTH_TOKEN) {
      return res.status(401).json({ error: "Unauthorized" });
    }
    const { documents, questions } = req.body;
    if (!questions || !Array.isArray(questions) || questions.length === 0) {
      return res.status(400).json({ error: "Questions array is required." });
    }
    
    if (!documents) {
      const answerPromises = questions.map(question => getAnswerForQuestion(question));
      const answers = await Promise.all(answerPromises);
      console.log("--- Q&A Log ---");
      questions.forEach((q, i) => {
          console.log(`Q${i + 1}: ${q}`);
          console.log(`A${i + 1}: ${answers[i]}`);
      });
      console.log("--- End of Q&A Log ---");
      return res.status(200).json({ answers: answers });
    }

    let docIdForQuery = null;

    try {
        // --- NORMAL PROCESSING LOGIC ---
        console.log(`Validating and processing document from URL: ${documents}`);
        
        const headResponse = await axios.head(documents, { timeout: 10000 });
        const contentType = headResponse.headers['content-type']?.split(';')[0];
        const contentLength = headResponse.headers['content-length'];

        if (!contentType) {
            throw new Error("Could not determine content type from URL.");
        }
        
        const maxFileSizeInBytes = 100 * 1024 * 1024; // 100 MB
        if (contentLength && parseInt(contentLength, 10) > maxFileSizeInBytes) {
            throw new Error(`File size (${(contentLength / 1024 / 1024).toFixed(2)} MB) exceeds the 100 MB limit.`);
        }

        let extractedText;
        const filename = documents.split('/').pop().split('?')[0];
        docIdForQuery = `run-${Date.now()}`;

        const response = await axios.get(documents, { responseType: 'arraybuffer', timeout: 30000 });
        const buffer = Buffer.from(response.data);

        if (contentType === "application/pdf") {
            extractedText = await processPdfBufferToText(buffer);
        } else if (contentType.includes("text/html")) {
            extractedText = processHtmlToText(buffer);
        } else {
            throw new Error(`Unsupported content type: '${contentType}'. Only 'application/pdf' and 'text/html' are supported.`);
        }

        if (!extractedText || !extractedText.trim()) {
            throw new Error("No text could be extracted from the document.");
        }

        await embedAndStoreChunks(extractedText, filename, docIdForQuery);
        
        await new Promise(resolve => setTimeout(resolve, 10000));
        
        console.log(`Document processing and embedding for run ID ${docIdForQuery} is complete.`);

        const answerPromises = questions.map(question => getAnswerForQuestion(question, docIdForQuery));
        const answers = await Promise.all(answerPromises);

        console.log("--- Q&A Log ---");
        questions.forEach((q, i) => {
            console.log(`Q${i + 1}: ${q}`);
            console.log(`A${i + 1}: ${answers[i]}`);
        });
        console.log("--- End of Q&A Log ---");

        return res.status(200).json({ answers: answers });

    } catch (error) {
        console.error("Error during document processing in hackrxRun:", error);
        const answers = questions.map(() => `Error: ${error.message || 'An unexpected error occurred during document processing.'}`);
        return res.status(400).json({ answers });
    }
  });
});

function chunkText(text) {
    const paragraphs = text.split(/\n\s*\n/);
    const chunks = [];
    const maxChunkSize = 2000;

    for (const p of paragraphs) {
        if (p.trim().length === 0) continue;

        if (p.length <= maxChunkSize) {
            chunks.push(p.trim());
        } else {
            const sentences = p.match(/[^.!?]+[.!?]+/g) || [p];
            let currentChunk = "";
            for (const s of sentences) {
                if ((currentChunk + s).length > maxChunkSize) {
                    chunks.push(currentChunk.trim());
                    currentChunk = s;
                } else {
                    currentChunk += " " + s;
                }
            }
            if (currentChunk.trim().length > 0) {
                chunks.push(currentChunk.trim());
            }
        }
    }
    console.log(`Chunked text into ${chunks.length} pieces.`);
    return chunks;
}



    


