import dotenv from "dotenv";
dotenv.config();
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf"
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MistralAIEmbeddings } from "@langchain/mistralai";
import { Pinecone } from '@pinecone-database/pinecone'
const path="./SMARTSTAY REPORT-2 (1).pdf"

const loader = new PDFLoader(path)

const docs = await loader.load()

const embeddings = new MistralAIEmbeddings({
  apiKey: process.env.MISTRAL_API_KEY,
  model: "mistral-embed"
});

const pc = new Pinecone({ apiKey: 'pcsk_5h6quG_SrmFgJJHny39HzPsz66F55ntBGJYeVhvTw4DLMGrZTU87ordfeRmRui8FpsuDEQ' });
const indexName = 'rag';

const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
})

const chunks = await splitter.splitDocuments(docs);

// object with content and embedding
const result = await Promise.all(chunks.map(async (chunk) => {
    const embedding = await embeddings.embedDocuments([chunk.pageContent])
    return {
        content: chunk.pageContent,
        embedding: embedding[0]
    }
}));

console.log(result);

const index = await pc.Index(indexName)

const vectors = result.map((item, i) => ({
  id: `chunk-${i}`,
  values: item.embedding,
  metadata: {
    content: item.content,
  },
}));

console.log(vectors.length);
console.log(vectors[0]);

const response = await index.upsert({
  records: vectors
});

console.log(response);

const queryEmbedding = await embeddings.embedQuery("What is the report about?")

const queryResponse = await index.query(
  {
    vector: queryEmbedding,
    topK: 3,
    includeMetadata: true,
  }
)

// console.log(JSON.stringify(queryResponse, null, 2));

const context = queryResponse.matches
  .map(match => match.metadata.content)
  .join("\n\n");

console.log(context);