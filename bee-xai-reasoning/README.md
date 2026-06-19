# bee-xai-reasoning

**Raciocínio Automatizado Aplicado à Explicabilidade de Modelos Preditivos na Apicultura de Precisão**

Projeto da disciplina de Inteligência Artificial Explicável — IFCE Campus Fortaleza, Mestrado em Ciência da Computação.


---

### O que já foi feito

| # | Atividade |  |
|---|---|---|
| 1 | Definição do escopo final (K-means + Árvore de Decisão + PySAT, sem SMT/LSTM nesta etapa) |
| 2 | Aquisição de dados reais (HiveTool.net, colmeia FHA_Stade1, 30 dias, granularidade de 5 min) |
| 3 | Limpeza e exploração dos dados (temperatura, umidade, peso) |
| 4 | Clusterização K-means (K=2 a 6) com seleção do melhor K via *silhouette score* | 
| 5 | Treinamento de Árvore de Decisão como modelo substituto (*surrogate*) do K-means, com medição de fidelidade | 
| 6 | Compilação da árvore em fórmula proposicional (CNF) | 
| 7 | Extração de Razões Suficientes Mínimas para cada regra | 
| 8 | Verificação formal do axioma biológico de termorregulação (33–36°C) via PySAT | 
| 9 | Mapeamento de clusters para rótulos semânticos + justificativas em linguagem natural |
| 10 | Geração de gráficos e relatório intermediário |

### O que ainda falta

| # | Atividade ||
|---|---|---|
| 11 | Ampliar a base de dados para mais de uma colmeia, validando se os padrões se generalizam | 
| 12 | Análise mais aprofundada da fidelidade árvore↔K-means (validação cruzada, não só *holdout*) | 
| 13 | Refinar o protocolo de verificação biológica para outros axiomas além da termorregulação | 
| 14 | Comparação qualitativa com explicações aproximadas (SHAP/LIME) sobre o mesmo modelo | 
| 15 | artigo |  

---

## Como executar


```bash
git clone <url-do-seu-repositorio>
cd bee-xai-reasoning

python3 -m venv venv

source venv/bin/activate          # Linux / Mac
venv\Scripts\activate             # Windows 

pip install -r requirements.txt

#Execute os scripts em ordem (cada um depende do output do anterior)
cd src
python 01_explorar_dados.py
python 02_kmeans.py
python 03_arvore_surrogate.py
python 04_compilar_cnf.py
python 05_razoes_suficientes_minimas.py
python 06_verificacao_biologica_sat.py
python 07_justificativas_naturais.py
```

Cada script imprime seus resultados no terminal e salva arquivos (gráficos `.png`, tabelas `.csv`) na pasta `results/`. Não é necessário rodar tudo de uma vez: pode rodar um script por vez para visualizar o resultado antes de seguir para o próximo.



---

## Resultados obtidos até o momento

### 1. Dados

Dados reais da colmeia **FHA_Stade1**, obtidos via [HiveTool.net](http://hivetool.net) — a mesma fonte de dados usada por Maciel (2018) e Braga et al. (2020a), os trabalhos de referência do grupo de pesquisa do orientador. Período de 30 dias (18/05 a 18/06/2026), granularidade de 5 minutos, totalizando 9.142 registros sem valores faltantes nas variáveis de interesse (peso, temperatura interna, umidade interna).

![Séries temporais](results/01_series_temporais.png)

### 2. Clusterização K-means

O melhor número de clusters, segundo o *silhouette score*, foi **K=3** (silhouette = 0,549), superior a K=2 (0,446) e às opções com K maior (K=4 a 6, entre 0,49 e 0,51).

![Silhouette scores](results/02_silhouette_scores.png)
![Clusters no tempo](results/03_clusters_no_tempo.png)

Os três clusters identificados, com seus perfis médios:

| Cluster | Peso médio (kg) | Temp. média (°C) | Umidade média (%) | Rótulo semântico atribuído |
|---|---|---|---|---|
| 0 | 26,6 | 35,0 | 57,3 | Colônia em estabelecimento (peso baixo) |
| 1 | 45,3 | 34,0 | 56,7 | Estado estável de baixa umidade interna |
| 2 | 45,6 | 35,0 | 62,7 | Estado estável de alta umidade interna |

### 3. Árvore de decisão como surrogate do K-means

Uma árvore de decisão com profundidade 5 reproduziu os rótulos do K-means com **100% de fidelidade** no conjunto completo de dados — ou seja, a árvore concorda perfeitamente com o K-means em todas as 9.142 observações, validando seu uso como modelo substituto para fins de extração de explicações.

![Árvore surrogate](results/04_arvore_surrogate.png)

### 4. Razões Suficientes Mínimas

A compilação da árvore em fórmula proposicional permitiu extrair, para cada uma das 11 regras da árvore, o menor subconjunto de condições que ainda garante a classificação. Em média, as explicações mínimas foram **28,6% menores** do que os caminhos completos da árvore — em um caso, uma regra que originalmente exigia 2 condições foi reduzida a apenas 1 condição necessária e suficiente.

Exemplo de justificativa gerada automaticamente em linguagem natural:

> *"A colônia está classificada como 'Estado estável de alta umidade interna' porque o peso da colmeia é maior que 38,50 kg E a umidade interna é maior que 60,65% E a temperatura interna é maior que 34,35°C."*

### 5. Verificação formal de consistência biológica

Usando PySAT, verificamos se o cluster identificado como "ótimo" (menor variância de temperatura, cluster 0) respeita formalmente o axioma biológico de termorregulação (33°C ≤ temperatura ≤ 36°C, baseado em Kleinhenz et al., 2003).

**Resultado relevante**: as regras da árvore que levam ao cluster 0 **não impõem nenhuma restrição explícita de temperatura** — elas dependem apenas de peso e umidade. Isso significa que, embora os dados observados desse cluster fiquem empiricamente dentro da faixa de termorregulação, o modelo **não garante formalmente** esse comportamento; ele apenas o reproduz como correlação estatística dos dados de treino. Esse é exatamente o tipo de auditoria biológica que a proposta original do projeto previa ser possível com raciocínio automatizado, e o resultado é cientificamente honesto: ele expõe uma lacuna real entre o que o modelo faz e o que seria desejável que ele garantisse.

---

## Maiores dificuldades encontradas

1. **Disponibilidade de dados históricos do HiveTool.net.** O link oficial do "Data Center" com arquivo histórico (2012–2018), citado na proposta original e usado pelos artigos de Maciel/Braga, estava com instabilidades. Foi necessário baixar manualmente dados da colmeia individual disponível no painel em tempo real do site.

2. **Ajuste do algoritmo de compilação para PySAT.** A tradução de fronteiras de decisão do K-means (baseadas em distância euclidiana) para fórmulas puramente proposicionais não é direta, pois envolve inequações lineares sobre variáveis reais. A solução adotada —> usar a árvore de decisão como modelo substituto (*surrogate*) -> resolveu esse problema, mas exigiu uma etapa adicional de validação de fidelidade que não estava detalhada na proposta inicial.

3. **Definição de qual cluster é "ótimo" para fins de verificação biológica.** O K-means não atribui rótulos semânticos aos clusters; foi necessário decidir um critério objetivo (menor variância de temperatura) para identificar o cluster a ser auditado, o que é uma escolha metodológica que precisa ser melhor justificada na versão final do artigo.
