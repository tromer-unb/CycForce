# Comece aqui — português

1. Instale Python 3.10+ e clone: git clone https://github.com/tromer-unb/CycForce.git
2. Entre na pasta CycForce, crie um ambiente com python -m venv .venv, ative-o e execute python -m pip install -e .
3. Execute python examples/predict.py examples/graphene_lin.extxyz.
4. Para usar uma estrutura própria, leia com ASE e associe atoms.calc = CycForce("model-1").
5. Escolha model-2 para maior preservação da curvatura no grafidino e model-3 para o contraste isotópico estudado. Verifique a adequação ao seu sistema.
6. Para adaptar, forneça energia total e forças DFT em EXTXYZ e use python -m cycforce.finetune --help. Separe treino, validação e teste por família e trajetória. O modelo original permanece intacto.

O tutorial PDF em inglês contém exemplos completos. Todos os cálculos são executados localmente; o GitHub não executa simulações. O CycForce é uma versão de pesquisa para carbono puro, sem promessa de precisão universal.
