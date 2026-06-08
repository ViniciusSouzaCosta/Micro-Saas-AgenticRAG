from datasets import Dataset
from agent import criar_agente_cidadao, buscar_constituicao

def rodar_avaliacao_automatizada():
    print("📈 Iniciando bateria de testes RAGAS automatizados...")
    agente = criar_agente_cidadao()
    
    # Gabarito criado pelo grupo para testar o sistema
    gabarito_perguntas = [
        "O governo pode cobrar imposto novo imediatamente?"
    ]
    gabarito_respostas = [
        "Não, a constituição proíbe a cobrança no mesmo exercício financeiro (ano) baseado no princípio da anterioridade."
    ]
    
    respostas_sistema = []
    contextos_recuperados = []
    
    for q in gabarito_perguntas:
        # 1. Executa o agente para pegar a geração do LLM
        res = agente.invoke({"input": q})
        respostas_sistema.append(res["output"])
        
        # 2. Simula a captura do contexto bruto para validação do RAGAS
        ctx = buscar_constituicao(q, modulo_filtro="tributario")
        contextos_recuperados.append([ctx])
        
    # Montar o dataset no formato exigido pelo RAGAS
    dados_teste = {
        "question": gabarito_perguntas,
        "answer": respostas_sistema,
        "contexts": contextos_recuperados,
        "ground_truth": gabarito_respostas
    }
    
    dataset_avaliacao = Dataset.from_dict(dados_teste)
    print("✅ Dataset gerado com sucesso!")
    print(f"Pergunta: {dados_teste['question'][0]}")
    print(f"Resposta Simplificada do Agente: {dados_teste['answer'][0]}")
    
    # Próximo passo aqui seria chamar o evaluate(dataset_avaliacao) do RAGAS
    # utilizando uma chave de API ou um endpoint local robusto.

if __name__ == "__main__":
    rodar_avaliacao_automatizada()