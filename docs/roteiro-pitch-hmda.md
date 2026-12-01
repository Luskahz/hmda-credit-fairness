# Roteiro de pitch — HMDA de 2018 a 2025

**Tempo total previsto:** 5 minutos. João apresenta até 2min30s. Lucas assume na metade. Os textos abaixo são falas prontas.

## João — 0:00 a 0:45 | Ideia e objetivo

Imagine dois pedidos de financiamento imobiliário. As pessoas declaram rendas parecidas, mas uma é aprovada e a outra é recusada. O que diferencia esses pedidos? E se a gente pegar a mesma ficha e mudar só a categoria de raça, a etnia ou a renda da área do imóvel, a previsão do modelo muda?

Partimos da hipótese de que essas informações poderiam mudar as previsões e as diferenças entre grupos. Também quisemos medir como as diferenças de recusa registradas pelas instituições variaram ao longo dos anos. Uma coisa é olhar o que aconteceu com os pedidos reais. Outra é pegar uma ficha e perguntar ao modelo: se eu mudar só este campo, sua resposta continua a mesma? A gente fez essas duas comparações.

## João — 0:45 a 1:30 | Base e seleção

Usamos o HMDA, uma base pública dos Estados Unidos com registros de financiamento imobiliário, de 2018 a 2025. Mantivemos pedidos de compra de residência principal com decisão conhecida. Um pedido aprovado entrou como aprovação mesmo quando a oferta não foi aceita.

Dos quase 138 milhões de registros lidos, cerca de 36 milhões passaram pelos filtros. Desses, cerca de 28 milhões tinham os 18 campos válidos. Foi essa a base do estudo. Por exemplo, se um pedido tinha o valor do imóvel, mas a categoria de etnia estava indisponível, ele ficava fora. Assim, todas as combinações foram comparadas sobre o mesmo conjunto de pedidos.

## João — 1:30 a 2:30 | Campos e treinamento

Chamamos de A o perfil do pedido, com informações como renda, dívida, valor solicitado e valor do imóvel. B reúne raça e etnia. C mostra a renda da área do imóvel em relação à região de referência. Se C vale 67%, a renda familiar mediana da área é 67% da mediana regional. A renda da pessoa continua registrada em A. Pense em alguém que ganha 100 mil dólares por ano e está de olho em dois imóveis. O salário é o mesmo. O que muda de um imóvel para o outro é a renda da vizinhança.

Treinamos dois modelos, uma regressão logística, que aprende pesos para as informações, e uma floresta, que combina as respostas de várias árvores de decisão. Testamos quatro combinações: A, A mais B, A mais C e A mais B mais C. Usamos os oito anos juntos e dividimos os pedidos em 70% para treinar, 20% para escolher o ponto de corte e 10% para testar. O corte é a nota mínima que o modelo precisa dar para a ficha contar como aprovada. Usamos os mesmos pedidos de teste em todas as combinações. Agora o Lucas vai mostrar o que mudou.

## Lucas — 2:30 a 3:25 | Resultado geral e mesma ficha

Incluir raça e etnia melhorou pouco a capacidade dos dois modelos de distinguir aprovações de recusas. Na regressão, porém, a diferença de recusa prevista entre pedidos negros e brancos passou de cerca de 11 para 28 pontos percentuais quando adicionamos essas informações.

Também fizemos um teste com cópias das mesmas fichas. Num dos cenários da regressão, a aprovação prevista caiu de 79% para 57% quando mudamos só a categoria de raça de branca para negra. Ao mudar só a etnia para hispânica ou latina, caiu para cerca de 70%. Ao mudar só para uma área de renda relativa maior, subiu para cerca de 83%. Quando mudamos os três campos juntos, ficou perto de 49% naquele cenário. Pra visualizar: pense em cem fichas. No primeiro cenário, o modelo aprovaria cerca de 79. Depois de trocar a categoria de raça, aprovaria cerca de 57. É a mesma informação financeira nas duas versões.

## Lucas — 3:25 a 4:10 | Mudança ao longo dos anos

[Mostre o gráfico de disparidade racial por ano e aponte para a linha das decisões registradas.]

Agora olhando para o que foi registrado no HMDA, em 2018 a taxa de recusa dos pedidos do grupo negro era quase 9 pontos percentuais maior que a do grupo branco. Em 2025, a diferença chegou a aproximadamente 11,5 pontos. Se você acompanhar a linha ano a ano, ela cai em 2019, volta a subir em 2020 e chega ao maior valor da série em 2025. Entre pedidos latinos e não latinos, a diferença também oscilou e passou de cerca de 4,3 para 4,6 pontos.

## Lucas — 4:10 a 5:00 | Conclusão, limites e aprendizado

O que a gente aprendeu foi que um modelo pode melhorar pouco na média e, mesmo assim, mudar bastante as previsões entre grupos. Se a gente olhasse só a nota geral do modelo, esse aumento na diferença entre grupos passaria despercebido.

O estudo mede disparidades. Para explicar suas causas, precisaríamos considerar outras informações e usar outro desenho de pesquisa. Quase oito milhões de pedidos elegíveis ficaram de fora por falta de algum campo válido. Também ficou em aberto quais características distinguem aprovados de recusados dentro da mesma faixa de renda declarada. Esse seria um próximo passo para responder com mais precisão à pergunta que abriu a apresentação.

## Gráficos para mostrar

- [Desempenho dos modelos por ano](../reports/local/hmda_multiano/desempenho_por_ano.png)
- [Diferença de recusa entre os grupos negro e branco](../reports/local/hmda_multiano/disparidade_racial_por_ano.png)
- [Diferença de recusa por etnia](../reports/local/hmda_multiano/disparidade_etnica_por_ano.png)
