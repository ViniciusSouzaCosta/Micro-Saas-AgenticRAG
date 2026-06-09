import os
import sys
import tempfile
import streamlit as str
from streamlit.runtime.scriptrunner import get_script_run_ctx
from langchain_community.llms.ollama import OllamaEndpointNotFoundError
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from agent import criar_agente_cidadao, db, embeddings


# ==================== PIPELINE STAGE: INGESTION & INDEXING ====================


def processar_e_indexar_documento(uploaded_file) -> bool:
    try:
        if uploaded_file.name.endswith(".pdf"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            loader = PyPDFLoader(tmp_path)
            paginas = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=150,
                length_function=len
            )
            chunks = text_splitter.split_documents(paginas)

            for chunk in chunks:
                chunk.metadata["modulo"] = "documentos_adicionados"
                chunk.metadata["artigo"] = f"PDF: {uploaded_file.name}"

            db.add_documents(chunks)
            db.persist()
            
            os.unlink(tmp_path)
            return True

        elif uploaded_file.name.endswith(".md"):
            conteudo_md = uploaded_file.getvalue().decode("utf-8")
            
            headers_to_split_on = [
                ("#", "modulo_adicionado"),
                ("##", "artigo_adicionado"),
                ("###", "subartigo_adicionado")
            ]
            markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
            chunks = markdown_splitter.split_text(conteudo_md)

            for chunk in chunks:
                chunk.metadata["modulo"] = "documentos_adicionados"
                chunk.metadata["artigo"] = f"MD: {uploaded_file.name}"

            db.add_documents(chunks)
            db.persist()
            return True

        return False
    except Exception as e:
        print(f"Erro na ingestão do documento: {e}")
        return False


# ==================== PIPELINE STAGE: UI & AGENT EXECUTION ====================


def main() -> None:
    str.set_page_config(
        page_title="Guia do Cidadão - Micro SaaS", 
        page_icon="⚖️", 
        layout="wide"
    )

    # --- SUB-STAGE: SIDEBAR & FILE INGESTION ---
    with str.sidebar:
        str.title("⚙️ Painel de Controle")
        str.write("Gerencie a base de conhecimento e as configurações do seu assistente.")
        str.divider()

        str.subheader("📁 Adicionar Nova Base Jurídica")
        
        uploaded_file = str.file_uploader(
            "Faça upload de leis, decretos ou markdowns", 
            type=["pdf", "md"],
            help="Formatos obrigatórios aceitos: PDF ou Markdown (.md) conforme o escopo do projeto."
        )

        if uploaded_file is not None:
            if str.button("🚀 Processar e Indexar Documento", use_container_width=True):
                with str.spinner("Fatiando documento e gerando embeddings semânticos..."):
                    sucesso = processar_e_indexar_documento(uploaded_file)
                    if sucesso:
                        str.success(f"✅ '{uploaded_file.name}' integrado à inteligência do agente!")
                        str.balloons()
                    else:
                        str.error("❌ Falha ao processar o arquivo. Verifique a estrutura interna do documento.")

            str.divider()
            str.caption("Desenvolvido para a avaliação de Micro SaaS com Agentic RAG.")

    # --- SUB-STAGE: MAIN CHAT INTERFACE ---
    str.title("⚖️ Guia do Cidadão Inteligente")
    str.markdown(
        "A **Constituição Federal** explicada de forma simples, direta e sem *juridiquês* para você."
    )
    str.divider()

    if "agente" not in str.session_state:
        str.session_state.agente = criar_agente_cidadao()

    if "messages" not in str.session_state:
        str.session_state.messages = []

    if not str.session_state.messages:
        str.info("💡 **Sugestões de perguntas para testar:**")
        col1, col2 = str.columns(2)
        with col1:
            str.code("O governo pode cobrar um imposto novo no mesmo dia?")
            str.code("A polícia pode entrar na minha casa à noite?")
        with col2:
            str.code("Quais são os direitos de férias de um trabalhador?")
            str.code("O que a lei diz sobre pequenas empresas e o MEI?")

    for message in str.session_state.messages:
        with str.chat_message(message["role"]):
            str.markdown(message["content"])

    if prompt := str.chat_input("Digite sua dúvida sobre seus direitos ou obrigações fiscais..."):
        str.session_state.messages.append({"role": "user", "content": prompt})
        with str.chat_message("user"):
            str.markdown(prompt)

        with str.chat_message("assistant"):
            with str.spinner("Consultando a lei e traduzindo termos técnicos..."):
                try:
                    resposta = str.session_state.agente.invoke({"input": prompt})
                    output_texto = resposta["output"]
                except OllamaEndpointNotFoundError:
                    output_texto = (
                        "🚨 **Ollama Não Encontrado:** O endpoint local não respondeu. "
                        "Certifique-se de executar `ollama serve` e ter o modelo instalado."
                    )
                except Exception:
                    output_texto = (
                        "⚠️ **Erro de Processamento:** Ocorreu uma falha ao rodar o modelo local. "
                        "Verifique se os dados estão indexados corretamente no banco de dados."
                    )

            str.markdown(output_texto)
            str.session_state.messages.append({"role": "assistant", "content": output_texto})


if __name__ == "__main__":
    if get_script_run_ctx() is None:
        print("Este projeto é um app Streamlit. Execute com: streamlit run app.py")
        sys.exit(0)

    main()