# Versão com capítulo integrado e apêndice no mesmo PDF

Esta versão substitui o pacote anterior com suplemento separado.

## Arquivos principais

- **main.tex**: documento principal; já inclui o capítulo integrado e o Apêndice A.
- **cap4-construcao-caracterizacao.tex**: fusão completa dos antigos capítulos IV e V.
- **apendice-a-dataset.tex**: detalhamento complementar, incluído após as referências.
- **main.pdf**: dissertação completa recompilada, incluindo o apêndice.
- **capitulo-integrado.pdf**: extração do capítulo IV para facilitar a revisão.
- **apendice-a-dataset.pdf**: extração do Apêndice A para facilitar a revisão.

Os antigos arquivos cap4-dataset.tex e cap5-diagnostico.tex foram retirados deste pacote para evitar ambiguidade. O suplemento separado também foi substituído pelo apêndice; não é necessário compilá-lo à parte.

## Utilização no Overleaf

Importe este ZIP como um novo projeto e selecione **main.tex** como documento principal. Essa opção evita misturar os arquivos desta versão com cópias antigas. Se atualizar um projeto existente, substitua main.tex e os fontes correspondentes e retire os dois arquivos antigos dos capítulos IV e V.

Compile main.tex normalmente com pdfLaTeX e BibTeX. As referências ao apêndice e sua numeração são automáticas. Todos os arquivos de imagens necessários estão incluídos.

## Organização e paginação conferidas

- Capítulo IV: Construção e Caracterização do Dataset ERA5–Radar Sumaré; 18 páginas, páginas impressas 48–65.
- Capítulo V: Metodologia; início na página 66.
- Capítulo VI: Resultados; início na página 82.
- Apêndice A: Detalhamento da construção e caracterização do dataset; 23 páginas, páginas impressas 91–113.
- PDF completo: 130 páginas, incluindo elementos pré-textuais e apêndice.

O aumento do total em relação ao pacote anterior decorre da incorporação do material complementar ao mesmo PDF. O apêndice fica depois dos resultados e das referências e não alonga o percurso do leitor até os resultados. A mudança de 19 para 18 páginas no capítulo integrado resulta da nova composição após atualizar as remissões ao apêndice.

## Conteúdo preservado

O capítulo principal mantém fontes, domínio, validade observacional, construção das amostras, escopos distintos das auditorias, cobertura, distribuições, extremos, associações atmosféricas, estrutura temporal e espacial, PCA, regimes, diferenças entre períodos e implicações experimentais.

O apêndice contém cinco seções: A.1 inventário e paleta; A.2 geometria, recortes e armazenamento; A.3 procedimentos das verificações; A.4 amostragem e estatísticas derivadas; A.5 definições e diagnósticos complementares. Figuras e tabelas possuem numeração própria do apêndice. A bibliografia é compartilhada com o texto principal.

Os rótulos cap:dados e cap:diagnostico apontam para o capítulo integrado. Os nomes físicos cap6-metodologia.tex, cap7-resultados.tex e cap8-conclusao.tex foram mantidos; o LaTeX determina a nova numeração exibida.

## Validação e limites

Compilação concluída sem referências ou citações indefinidas. Fontes .tex de nível superior com no máximo 200 caracteres por linha. Persistem dois pequenos avisos de largura no capítulo III, anteriores à fusão. Não foram alterados resultados científicos nem preenchidos os elementos pré-textuais provisórios do projeto recebido.

A origem dos extremos de umidade relativa continua declarada como não demonstrada pela evidência disponível; não foi acrescentada confirmação sem verificação específica nos arquivos brutos. Permanecem também as limitações de cobertura provisória, quantização, dependência das observações e composição temporal desigual.

Base: AILAB-CEFET-RJ/rionowcastdf, branch chore/reorganizar-estrutura, commit 55d271e69ff9e566582d21049799aa491001b115. Os arquivos deste pacote não foram publicados no GitHub, que recusou a tentativa anterior de escrita com HTTP 403.
