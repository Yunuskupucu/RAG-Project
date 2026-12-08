from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


load_dotenv()

# Anchor the store to the project root so it is the same no matter
# which directory a script is launched from.
PERSIST_DIRECTORY = str(Path(__file__).resolve().parent / ".chroma")
COLLECTION_NAME = "rag-chroma"

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

vectorstore = Chroma(                   # Kaydedilenler buradan çağırılıyor.
    collection_name=COLLECTION_NAME,
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=OpenAIEmbeddings(),
)

retriever = vectorstore.as_retriever()


def ingest() -> None:
    """Load the blog posts, split them and (re)build the Chroma collection."""
    docs = [WebBaseLoader(url).load() for url in urls]
    docs_list = [item for sublist in docs for item in sublist]

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500, chunk_overlap=0
    )
    splits = text_splitter.split_documents(docs_list)

    # Burada kayıt ediliyor. Clear first so re-running does not add duplicates.
    vectorstore.reset_collection()
    vectorstore.add_documents(splits)
    print(f"Ingested {len(splits)} chunks into {PERSIST_DIRECTORY}")


if __name__ == "__main__":
    ingest()
