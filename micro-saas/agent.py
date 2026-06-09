from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain.agents import tool

# Inicializações globais
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
llm = Ollama(model="qwen2.5", temperature=0.1) # Modelo open-source com ótima resposta didática


def _log_process(message: str) -> None:
    print(message, flush=True)

def _buscar_constituicao_raw(query: str, modulo_filtro: str = None) -> str:
    _log_process(f"Processo: buscando contexto na base para '{query}'")
    kwargs = {}
    if modulo_filtro:
        kwargs["filter"] = {"modulo": modulo_filtro}
        
    # Busca por similaridade trazendo os 3 blocos mais relevantes
    resultados = db.similarity_search(query, k=3, **kwargs)
    
    retorno = ""
    for doc in resultados:
        artigo = doc.metadata.get("artigo", "Desconhecido")
        retorno += f"\n[Fonte: {artigo}]\n{doc.page_content}\n---"
    if retorno.strip():
        _log_process("Processo: contexto recuperado com sucesso")
    else:
        _log_process("Processo: nenhum contexto relevante encontrado")
    return retorno


@tool
def buscar_constituicao(query: str, modulo_filtro: str = None) -> str:
    """Busca trechos da constituição no banco de dados.
    Use modulo_filtro='tributario' ou 'fundamentais' se souber o tema."""
    return _buscar_constituicao_raw(query, modulo_filtro)


def _montar_prompt_rag(pergunta: str, contexto: str) -> str:
    return f"""Você é o Guia do Cidadão, um assistente jurídico especializado em traduzir a Constituição Federal para linguagem simples e didática.

Regras:
- Responda em português claro, objetivo e amigável.
- Use somente as informações do CONTEXTO.
- Se o contexto não trouxer base suficiente, diga explicitamente que não encontrou base na Constituição para responder com segurança.
- Sempre cite as fontes no final, usando os marcadores [Fonte: ...] quando existirem.

PERGUNTA:
{pergunta}

CONTEXTO:
{contexto if contexto.strip() else 'Sem contexto recuperado.'}

RESPOSTA (didática e com fontes):
"""

def criar_agente_cidadao():
    class GuiaCidadaoExecutor:
        def invoke(self, inputs: dict) -> dict:
            pergunta = str(inputs.get("input", "")).strip()
            _log_process(f"Processo: pergunta recebida -> {pergunta}")
            contexto = _buscar_constituicao_raw(pergunta)

            _log_process("Processo: montando prompt final para o modelo local")
            prompt = _montar_prompt_rag(pergunta=pergunta, contexto=contexto)
            _log_process("Processo: enviando prompt ao qwen2.5 no Ollama")
            resposta = llm.invoke(prompt)
            _log_process("Processo: resposta recebida do modelo")

            return {"output": str(resposta).strip()}

    return GuiaCidadaoExecutor()