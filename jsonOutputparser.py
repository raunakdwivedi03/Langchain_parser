from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="goole/gemma-2-2b-it",
    task="text-generation",
    max_new_tokens=256,
    temperature=0.7
)

model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

template = PromptTemplate(
    template="""
Give me the name, age, and city of a fictional person.

{format_instruction}
""",
    
    partial_variables={
        "format_instruction": parser.get_format_instructions()
    }
)

prompt = template.format()

chain=template|model|parser

result=chain.invoke({'topic':'black hole'})


print(result)


