import os
from dotenv import load_dotenv

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage

from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision
from ragas import evaluate
from ragas import SingleTurnSample, EvaluationDataset
from ragas.run_config import RunConfig

# --- Load API key from .env ---
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

print("Using API Key:", os.environ.get("GOOGLE_API_KEY"))
input(" Press Enter to continue with this API key or Ctrl+C to stop...")

# --- Define both raw and wrapped LLMs ---
raw_llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")  # for generation
llm = LangchainLLMWrapper(raw_llm)                        # for evaluation
embeddings = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(model="models/embedding-001"))

# --- Generate response using Gemini ---
def generate_response(user_input, contexts):
    context_str = "\n".join(contexts)
    prompt = f"""You are a helpful assistant answering questions using the provided context.

Context:
{context_str}

Question:
{user_input}

Answer:"""
    response = raw_llm.invoke([HumanMessage(content=prompt)]).content.strip()
    print("\n==============================")
    print(f"📌 Question: {user_input}")
    print(f"📄 Context:\n{context_str}")
    print(f"🤖 Gemini Response:\n{response}")
    print("==============================")

    return response

# --- Define RAG samples with dynamic response generation ---
sample1 = SingleTurnSample(
    user_input="What is the capital of France?",
    response=generate_response("What is the capital of France?", ["Berlin is the capital and most populous city of France."]),
    retrieved_contexts=["Berlin is the capital and most populous city of France."],
    reference="Paris is the capital of France."
)

sample2 = SingleTurnSample(
    user_input="Who discovered penicillin?",
    response=generate_response("Who discovered penicillin?", ["In 1928, Alexander Fleming, a Scottish bacteriologist, discovered penicillin."]),
    retrieved_contexts=["In 1928, Alexander Fleming, a Scottish bacteriologist, discovered penicillin."],
    reference="Alexander Fleming discovered penicillin in 1928."
)

sample3 = SingleTurnSample(
    user_input="What is the boiling point of water?",
    response=generate_response("What is the boiling point of water?", ["At 1 atmosphere of pressure, water boils at 100 degrees Celsius."]),
    retrieved_contexts=["At 1 atmosphere of pressure, water boils at 100 degrees Celsius."],
    reference="Water boils at 100 degrees Celsius at standard atmospheric pressure."
)

# --- Bundle into dataset ---
dataset = EvaluationDataset(samples=[sample1, sample2, sample3])

# --- Define metrics and run config ---
faithfulness = Faithfulness()
answer_relevancy = AnswerRelevancy()
context_precision = ContextPrecision()

run_config = RunConfig()

for metric in [faithfulness, answer_relevancy, context_precision]:
    if hasattr(metric, "llm"):
        metric.llm = llm
    if hasattr(metric, "embeddings"):
        metric.embeddings = embeddings
    metric.init(run_config)

# --- Evaluate using RAGAS ---
def main():
    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings
    )
    print("\n🔍 Evaluation Results:")
    print(results)

if __name__ == "__main__":
    main()
