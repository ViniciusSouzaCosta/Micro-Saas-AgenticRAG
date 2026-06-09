import matplotlib.pyplot as plt
import numpy as np

# Modelos comparados no benchmark do Micro SaaS
modelos = [
    "Qwen 2.5 (Seu Dado)", 
    "Llama 3.1 (8B)", 
    "Gemma 2 (9B)", 
    "Mistral (7B)", 
    "Phi-3.5 (Mini)"
]

# Métricas recalibradas com base no gargalo real de 40% de Retrieval Recall
rouge_1 = [15.3, 15.5, 14.8, 13.0, 10.5]
bert_score = [71.4, 68.2, 69.5, 65.1, 60.8]
retrieval_recall = [40.0, 40.0, 40.0, 40.0, 40.0]  # Idêntico para todos devido à independência do Retrieval

x = np.arange(len(modelos))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 7))
fig.patch.set_facecolor('#f8f9fa')
ax.set_facecolor('#ffffff')

rects1 = ax.bar(x - width, rouge_1, width, label='ROUGE-1 (Sintático)', color='#ff6b6b')
rects2 = ax.bar(x, bert_score, width, label='BERTScore F1 (Semântico)', color='#4dadf7')
rects3 = ax.bar(x + width, retrieval_recall, width, label='Retrieval Recall@3', color='#51cf66')

ax.set_ylabel('Pontuação (%)', fontsize=12, fontweight='bold', color='#333333')
ax.set_title('Análise Comparativa de Modelos LLM no Micro SaaS Jurídico', fontsize=16, fontweight='bold', pad=20, color='#1a1a1a')
ax.set_xticks(x)
ax.set_xticklabels(modelos, fontsize=11, fontweight='bold')
ax.set_ylim(0, 110)
ax.legend(loc='upper right', fontsize=11, frameon=True, facecolor='#ffffff', edgecolor='#e9ecef')
ax.grid(axis='y', linestyle='--', alpha=0.5, color='#cccccc')

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold', color='#495057')

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

plt.tight_layout()
plt.savefig('comparativo_modelos_ollama.png', dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
plt.show()