import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings

def iniciar_ingestao():
    print("🚀 Iniciando ingestão da base de conhecimento...")
    
    # 1. Configurar o modelo de Embedding local via Ollama
    embeddings = OllamaEmbeddings(model="nomic-embed-text") # Conforme sugerido no PDF
    
    # 2. Definir os níveis de quebra do Markdown
    headers_to_split_on = [
        ("#", "modulo"),
        ("##", "artigo"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    
    documentos_finais = []
    pasta_data = "./data"
    
    # 3. Ler todos os arquivos .md da pasta data
    for arquivo in os.listdir(pasta_data):
        if arquivo.endswith(".md"):
            caminho_completo = os.path.join(pasta_data, arquivo)
            with open(caminho_completo, "r", encoding="utf-8") as f:
                conteudo_md = f.read()
                
            # Realiza o chunking respeitando a estrutura do Markdown
            chunks = markdown_splitter.split_text(conteudo_md)
            documentos_finais.extend(chunks)
            
    # 4. Salvar no Banco Vetorial persistente (ChromaDB)
    vectorstore = Chroma.from_documents(
        documents=documentos_finais,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    vectorstore.persist()
    print(f"✅ Ingestão concluída! {len(documentos_finais)} chunks salvos com metadados.")

if __name__ == "__main__":
    iniciar_ingestao()