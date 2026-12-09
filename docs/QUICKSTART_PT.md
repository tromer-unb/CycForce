# Comece aqui — português

O CycForce é formado por código Python e três modelos pré-treinados. **Não é obrigatório instalar o pacote CycForce.** É necessário ter Python 3.10+ e as dependências NumPy, SciPy e ASE.

## 1. Obter o código

```bash
git clone https://github.com/tromer-unb/CycForce.git
cd CycForce
```

Sem Git, baixe o ZIP no botão Code, extraia e abra um terminal na pasta.

## 2. Ambiente Conda (recomendado)

```bash
conda env create -f environment.yml
conda activate cycforce
```

## 3. Alternativa sem Conda

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

No PowerShell: `.venv\Scripts\Activate.ps1`. Se as dependências já estiverem instaladas, pule a criação do ambiente.

## 4. Executar diretamente

Na raiz do projeto:

```bash
python -m examples.predict examples/graphene_lin.extxyz
```

Não é necessário instalar o CycForce para executar esse comando. Para importar o pacote em scripts de outras pastas, execute opcionalmente `python -m pip install -e .`.

## 5. Escolher o modelo e adaptar

Use model-1 como ponto de partida geral, model-2 para maior preservação de curvatura do grafidino e model-3 para o contraste isotópico estudado. Avalie no seu próprio domínio. Para fine-tuning, forneça energias totais e forças DFT em EXTXYZ e use `python -m cycforce.finetune --help`. Separe treino, validação e teste por família e trajetória; o modelo original permanece intacto.

Veja o [guia PDF](CycForce_User_Guide.pdf), [instalação detalhada](INSTALL.md) e [treinamento](TRAINING.md). Não há pacote oficial publicado no PyPI ou no conda-forge. Todos os cálculos são locais, sem GitHub Actions.

## Optional HPC acceleration

See [HPC acceleration](ACCELERATION.md) for CUDA, compiled CPU, MPI, PBS scripts, GPU output-coefficient fitting and measured carbon benchmarks. Existing CPU commands remain valid.
