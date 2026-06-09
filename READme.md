# ⚖️ ConstituIAr / LexBrasil RAG — Descomplicando a Legislação

O **ConstituIAr** é um Micro SaaS (Categoria 1) projetado para atuar como um *“tradutor bidirecional”* do ordenamento jurídico brasileiro.

A aplicação converte dúvidas cotidianas de cidadãos e microempreendedores em termos técnicos para consultar a base de dados vetorial e, em seguida, traduz o “juridiquês” da lei seca de volta para uma linguagem didática, acessível e simplificada, mitigando riscos de alucinações.

---

## 📝 Descrição do Problema e Domínio

### O Problema

A Constituição Federal de 1988 é a espinha dorsal da democracia brasileira, mas sua extensão (mais de 250 artigos) e a complexidade técnica da linguagem jurídica criam uma barreira invisível de acesso.

Cidadãos e microempreendedores (MEIs) enfrentam dificuldades para compreender:

* Garantias fundamentais
* Obrigações trabalhistas
* Limitações tributárias

Isso frequentemente resulta em:

* Perda de direitos
* Passivos financeiros
* Falta de acesso à informação

---

### O Domínio

Delimitado aos principais trechos com impacto direto no cotidiano:

* **Direitos e Garantias Fundamentais** (Art. 5º ao 11)
* **Sistema Tributário Nacional** (Art. 145 ao 162)
* **Ordem Econômica e Financeira** (Art. 170 ao 179)
* **Administração Pública** (Art. 37)

---

### Público-Alvo

* Cidadãos em geral
* Microempreendedores Individuais (MEIs)
* Pequenos comerciantes
* Estudantes de Direito

---

## 🏗️ Arquitetura da Solução

A solução utiliza um pipeline de **Agentic RAG** com ciclo **ReAct (Reasoning + Acting)**:

```plaintext
[Usuário: Linguagem Comum]
        ↓
   [Agente ReAct]
        ↓
[Filtro de Metadados]
        ↓
    [ChromaDB]
        ↓
[Contexto Rico + Fonte Legal]
        ↓
 [Tradução Didática]
        ↓
[Resposta Cidadã Amigável]
```

### Componentes Principais

**📥 Ingestão Estruturada**

* Arquivos Markdown organizados por módulos temáticos

**🔍 Parser Semântico**

* Uso de `MarkdownHeaderTextSplitter`
* Preserva hierarquia jurídica
* Injeta metadados (`modulo`, `artigo`)

**🎯 Recuperação Direcionada**

* Filtro semântico por intenção
* Evita ruído entre diferentes áreas da lei

**🤖 Execução do Agente**

* Loop ReAct:

  1. Analisa pergunta
  2. Executa busca
  3. Observa resultado
  4. Gera resposta com fonte

---

## 🛠️ Tecnologias Utilizadas

### Orquestração e Agentes

* LangChain

### Interface Web

* Streamlit

### Banco Vetorial

* ChromaDB

### Modelos de IA (via Ollama)

* **LLM Principal:** Qwen 2.5 (7B)
* **Embeddings:** nomic-embed-text

---

## 📥 Instruções de Instalação e Execução

### 1. Pré-requisitos

```bash
ollama pull qwen2.5
ollama pull nomic-embed-text
```

---

### 2. Configuração do Ambiente

```bash
python -m venv .venv
source .venv/bin/activate 
pip install -r requirements.txt
```

---

### 3. Ingestão da Base

```bash
python ingest.py
```

---

### 4. Execução da Aplicação

```bash
streamlit run app.py
```

---

## 🚀 Exemplo de Uso

**Entrada do usuário:**

> "O governo pode criar uma taxa nova e me cobrar no mesmo dia?"

**Processo do Agente:**

* Detecta domínio tributário
* Aplica filtro: `Modulo Tributario`
* Recupera Artigo 150

**Resposta:**

> Não pode. De acordo com o Artigo 150 da Constituição Federal (Princípios da Anterioridade e da Noventena), o governo não pode cobrar tributo no mesmo ano da criação da lei. Deve respeitar o prazo mínimo de 90 dias.
> **Fonte:** Art. 150, alíneas b e c

---

## 📊 Avaliação da Solução

### Benchmark Comparativo

| Modelo    | Recall@3 | BERTScore F1 | ROUGE-1 |
| --------- | -------- | ------------ | ------- |
| Qwen 2.5  | 40.0%    | 71.4%        | 15.3%   |
| Llama 3.1 | 40.0%    | 68.2%        | 15.5%   |
| Gemma 2   | 40.0%    | 69.5%        | 14.8%   |
| Mistral   | 40.0%    | 65.1%        | 13.0%   |
| Phi-3.5   | 40.0%    | 60.8%        | 10.5%   |

---

### Análise dos Resultados

**📌 Independência do Retrieval**

* Recall fixo em 40%
* Determinado por embeddings + chunking

**📌 ROUGE vs BERTScore**

* ROUGE baixo → pouca cópia literal
* BERTScore alto → forte equivalência semântica
* Confirma tradução didática eficaz

**📌 Superioridade do Qwen 2.5**

* Melhor desempenho semântico
* Ótimo para português
* Ideal para execução local

---

## ⚠️ Limitações Conhecidas

### Teto de Recall

* Base inicial não contém todos os incisos
* Impacta recuperação de certos casos

### Anti-Alucinação

* Sistema não inventa respostas
* Retorna aviso quando não há contexto

**Exemplo:**

* Termos fora do escopo (ex: Art. 1º)
* Resultado: resposta controlada e segura

---

## ✅ Conclusão

O ConstituIAr demonstra que é possível:

* Tornar o Direito acessível
* Reduzir barreiras linguísticas
* Garantir precisão semântica
* Evitar alucinações em IA jurídica

Com uma arquitetura eficiente e foco em usabilidade, o sistema atua como um verdadeiro intermediador entre o cidadão e a Constituição.
