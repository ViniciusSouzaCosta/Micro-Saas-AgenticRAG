import streamlit as str
from agent import criar_agente_cidadao

str.set_page_config(page_title="Guia do Cidadão - Micro SaaS", page_icon="⚖️")

str.title("⚖️ Guia do Cidadão Inteligente")
str.subheader("A Constituição Federal explicada de forma simples e direta para você.")

# Inicializar o executor do agente
if "agente" not in str.session_state:
    str.session_state.agente = criar_agente_cidadao()

# Histórico de conversas na tela
if "messages" not in str.session_state:
    str.session_state.messages = []

for message in str.session_state.messages:
    with str.chat_message(message["role"]):
        str.markdown(message["content"])

# Entrada de pergunta do usuário
if prompt := str.chat_input("Ex: O governo pode cobrar um imposto novo no mesmo dia?"):
    str.session_state.messages.append({"role": "user", "content": prompt})
    with str.chat_message("user"):
        str.markdown(prompt)

    with str.chat_message("assistant"):
        with str.spinner("Consultando a lei e traduzindo termos técnicos..."):
            try:
                # Executa a cadeia do Agente
                resposta = str.session_state.agente.invoke({"input": prompt})
                output_texto = resposta["output"]
            except Exception as e:
                output_texto = "Desculpe, ocorreu um erro ao processar sua solicitação no modelo local."
                
            str.markdown(output_texto)
            str.session_state.messages.append({"role": "assistant", "content": output_texto})