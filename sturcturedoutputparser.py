from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

from langchain_core.output_parsers import structuredOutputParser,ResponseSchema


load_dotenv()

#define teh model 

llm=HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)
model=ChatHuggingFace(llm=llm)

#schema building 

schema=[
    ResponseSchema(name='fact_1',description='Fact 1 about tha topic'),
    ResponseSchema(name='fact_2',description='Fact 2 about tha topic'),
    ResponseSchema(name='fact_3',description='Fact 3 about tha topic')
]

parser=structuredOutputParser.from_response_schemas(schema)

#prompt 
template= PromptTemplate(
    template='Give 3 fact about {topic} \n {fromat_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instuction':parser.get_format_instruction()}
)

chain=template|model|parser

result=chain.invoke({
    'topic':'black hole'
})

print(result)
