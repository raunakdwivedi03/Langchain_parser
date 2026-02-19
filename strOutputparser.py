from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

# Load .env file     
load_dotenv()

# Hugging Face API model (STABLE)
llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7
)

model = ChatHuggingFace(llm=llm)

# Prompt 1: Detailed report
prompt_report = PromptTemplate(
    template="Write a detailed report on {topic}.",
    input_variables=["topic"]
)

# Prompt 2: Summary
prompt_summary = PromptTemplate(
    template="Write a 5 line summary of the following text:\n{text}",
    input_variables=["text"]
)

# Run chain
report_prompt = prompt_report.invoke({"topic": "Black hole"})
report_result = model.invoke(report_prompt)

summary_prompt = prompt_summary.invoke({"text": report_result.content})
summary_result = model.invoke(summary_prompt)

print("\n===== FINAL SUMMARY =====\n")
print(summary_result.content)
