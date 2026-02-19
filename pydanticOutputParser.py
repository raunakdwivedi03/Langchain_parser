from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()
 
#define the model

llm =HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)

model= ChatHuggingFace(llm=llm)

class Person(BaseModel):
    
    name: str=Field(description='name of the person')
    age: int = Field(gt=18,description='age of the person')
    city: str = Field(description='name of the city the person belongs to ')
    
parser=PydanticOutputParser(pydantic_object=Person)

template=PromptTemplate(
  template='generate the name , age and city of a fictional {palce} person\n{format_instruction}',
  input_variables=['place'],
  partial_variables={'format_instruction':parser.get_format_instruction()}
)    

prompt =template.invoke({'place':'indian'})

result =model.invoke(prompt)

final_result=parser.parse(result.content)

print(final_result)
    