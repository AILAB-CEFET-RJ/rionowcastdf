# Dissertação e artigo no mesmo projeto

Este pacote reúne a dissertação em português, com o capítulo IV integrado e o Apêndice A, e a versão do artigo traduzida para o inglês no template IEEE de conferência.

| Documento | Arquivo principal no Overleaf | PDF |
|---|---|---|
| Dissertação | `main.tex` | `main.pdf` |
| Artigo em inglês | `main-artigo.tex` | `main-artigo.pdf` |

Importe o ZIP como um único projeto. Em **Main document / Documento principal**, escolha um dos dois arquivos da tabela e recompile. O artigo não é inserido como capítulo ou apêndice: permanece um documento independente dentro da mesma pasta de projeto.

O conteúdo editável do artigo está em `artigo/main.tex`; as referências estão em `artigo/referencias.tex` e as figuras em `artigo/figuras/`. A classe IEEE fornecida encontra-se em `artigo/IEEEtran.cls`. O arquivo `main-artigo.tex` apenas configura os caminhos e chama o conteúdo do artigo. O artigo não usa a classe da dissertação.

A tradução inclui título, resumo, palavras-chave, corpo, tabelas, legendas, rótulos dos gráficos e diagrama. A identificação oficial da instituição e os nomes dos autores permanecem próprios. Valores e conclusões foram preservados; pontos decimais e separadores de milhares foram adaptados ao inglês. O artigo tem seis páginas incluindo referências.

A dissertação mantém seu texto em português e seu apêndice integrado. A documentação da fusão encontra-se em `LEIA-ME_FUSAO_IV_V.md`; a delimitação do artigo e o mapa das evidências estão em `artigo/`.

A fonte é a versão do repositório consultada no commit `2ec6e77879ef30b4795f5fa04200131cb253993c`. Esta edição não acrescenta resultados de treinamentos que não estejam documentados no texto-base. Autoria completa, contatos, conferência e regras finais de submissão ainda precisam ser definidos pelos autores.

Os arquivos .tex mantêm o máximo de 200 caracteres por linha. Nenhuma alteração foi publicada no repositório remoto.
