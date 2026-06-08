from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain.agents import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub

# Inicializações globais
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
llm = Ollama(model="qwen2.5", temperature=0.1) # Modelo open-source com ótima resposta didática

@tool
def buscar_constituicao(query: str, modulo_filtro: str = None) -> str:
    """Busca trechos da constituição no banco de dados. 
    Use modulo_filtro='tributario' ou 'fundamentais' se souber o tema."""
    
    kwargs = {}
    if modulo_filtro:
        kwargs["filter"] = {"modulo": modulo_filtro}
        
    # Busca por similaridade trazendo os 3 blocos mais relevantes
    resultados = db.similarity_search(query, k=3, **kwargs)
    
    retorno = ""
    for doc in resultados:
        artigo = doc.metadata.get("artigo", "Desconhecido")
        retorno += f"\n[Fonte: {artigo}]\n{doc.page_content}\n---"
    return retorno

def criar_agente_cidadao():
    tools = [buscar_constituicao]
    
    # Pull do prompt padrão de ReAct do LangChain Hub
    prompt = hub.pull("hwchase17/react")
    
    # Adaptando o contexto para o "tradutor de juridiquês"
    prompt.template = """Você é o Guia do Cidadão, um assistente jurídico especializado em traduzir a Constituição Federal para linguagem simples e didática.
    Sempre use a ferramenta de busca para encontrar a base legal e cite as fontes retornadas.
    Não invente leis. Se não encontrar a informação na base, diga que não sabe.

    Você tem acesso às seguintes ferramentas:
    {tools}

    Use o seguinte formato:
    Question: a pergunta que você deve responder
    Thought: você deve sempre pensar no que fazer
    Action: a ação a ser tomada, deve ser uma de [{tool_names}]
    Action Input: a entrada para a ação
    Observation: o resultado da ação
    ... (este pensamento/ação/observação pode se repetir 2 vezes)
    Thought: Agora eu sei a resposta final em linguagem simples e amigável.
    Final Answer: A resposta final traduzida de forma didática para o cidadão, incluindo o artigo citado como fonte.

    Begin!
    Question: {input}
    Thought:{agent_scratchpad}"""

    agent = create_react_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)