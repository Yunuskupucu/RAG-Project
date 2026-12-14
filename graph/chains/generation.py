from langchain_openai import  ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Same text as the rlm/rag-prompt hub prompt, kept local because
# langsmith refuses to pull public hub prompts by default.
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "human",
            "You are an assistant for question-answering tasks. Use the following "
            "pieces of retrieved context to answer the question. If you don't know "
            "the answer, just say that you don't know. Use three sentences maximum "
            "and keep the answer concise.\n"
            "Question: {question} \n"
            "Context: {context} \n"
            "Answer:",
        )
    ]
)

generation_chain = prompt | llm | StrOutputParser()