# Artigo ERA5–Radar Sumaré — versão para revisão

## Arquivos

- **main.tex**: artigo completo em inglês, no template IEEE de conferência fornecido.
- **main.pdf**: PDF compilado, com 6 páginas incluindo referências.
- **IEEEtran.cls**: classe fornecida no repositório; margens, colunas e tamanho do corpo não foram reduzidos.
- **referencias.tex**: referências em `thebibliography`, como no exemplo original do template. Não exige BibTeX.
- **figuras/fluxo.tex**: diagrama vetorial da integração.
- **figuras/diagnosticos.pdf**: gráfico vetorial com valores já documentados na dissertação.
- **gerar_figura.py**: script opcional para reproduzir o gráfico, com os valores explicitados.
- **MAPA_EVIDENCIAS.md**: correspondência entre as afirmações do artigo e os trechos consultados.

No projeto unificado, selecione **main-artigo.tex**, na pasta principal, como documento principal no Overleaf. O arquivo **main.tex** da pasta principal continua sendo o da dissertação. Para compilar somente esta subpasta, execute pdfLaTeX sobre o seu main.tex a partir dela. Compile com pdfLaTeX; uma instalação padrão atual do TeX Live contém os pacotes utilizados. Não é necessário carregar a classe da dissertação. As fontes textuais respeitam o limite de 200 caracteres por linha.

## Recorte editorial

Título: **Building and Characterizing the ERA5–Sumaré Radar Dataset for Generative Downscaling**.

A contribuição central é a construção e a caracterização empírica do conjunto, acompanhadas de comparações preliminares e da formulação de integração ao CorrDiff. O artigo é autônomo: não remete o leitor aos capítulos da dissertação e não usa números de fases internas como organização científica.

A versão consultada de `cap7-resultados.tex` contém títulos de seções, sem resultados finais dos modelos. Por isso, não foi inventado um ganho do CorrDiff ou tratado ensaio curto como treinamento completo. A execução posterior do treinamento, mencionada em outras conversas, não foi incorporada sem resultados documentados no texto usado como fonte.

Os ensaios funcionais foram sintetizados sem gráficos de perdas de duas atualizações. Os resultados preliminares de ridge e persistência foram mantidos com populações e limites explícitos. A origem dos extremos de umidade relativa continua não confirmada; a consistência da reconstrução não foi convertida em comprovação de origem nos arquivos brutos.

## Fonte e rastreabilidade

Repositório: https://github.com/AILAB-CEFET-RJ/rionowcastdf

Branch consultada: `chore/reorganizar-estrutura`.

Commit: `2ec6e77879ef30b4795f5fa04200131cb253993c`.

Texto-base: `dissertacao/2024_MSc_ViniciusSantos/`.

Template: `dissertacao/Conference-LaTeX-template_10-17-19/`.

Foram lidos o capítulo integrado, a metodologia, a estrutura de resultados e a bibliografia, além do arquivo de exemplo e da classe IEEE. O gráfico foi rediagramado a partir dos valores textuais; não houve reexecução dos diagnósticos. A redação não constitui publicação de dados nem pressupõe acesso público irrestrito ao acervo radar.

## Antes de submeter

1. Confirmar a conferência, o idioma aceito e o limite de páginas. Como não foram informados, esta versão adota inglês e 6 páginas no template fornecido.
2. Confirmar a lista e a ordem dos autores, afiliações e contatos. Foi incluído somente Vinicius Gonçalves dos Santos, sem inventar e-mail, ORCID ou coautorias. A participação do orientador e de outros colaboradores deve ser ajustada pelos autores.
3. Confirmar se a avaliação será anônima e se exige remoção de autoria e anonimização do repositório.
4. Se o foco desejado da submissão for desempenho do CorrDiff, incorporar resultados completos e pareados antes de reformular título, resumo e conclusões. Na versão atual, trata-se de contribuição de dados e diagnóstico, com integração metodológica.
5. Revisar a referência à comunicação pessoal do produtor e a forma de disponibilização dos artefatos de reprodução.

Nenhuma submissão ou alteração remota do repositório foi realizada.
