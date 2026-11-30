// Mesmas regras dos pipelines Python. Não treina nem altera os modelos.
export function prepararEntrada(respostas, esquema) {
  const valores = esquema.ordem_numericas.map(nome => {
    const valor = respostas[nome];
    return valor === null || valor === undefined ? esquema.preenchimentos[nome] : valor;
  });
  for (const [nome, categorias] of Object.entries(esquema.categorias)) {
    const valor = respostas[nome] === null || respostas[nome] === undefined ? -1 : respostas[nome];
    if (!categorias.includes(valor)) throw new Error(`Resposta inválida para ${nome}.`);
    valores.push(...categorias.map(categoria => Number(categoria === valor)));
  }
  if (![1, 2].includes(respostas[esquema.sexo])) throw new Error("Selecione o sexo registrado.");
  valores.push(respostas[esquema.sexo]);
  if (valores.length !== 30 || !valores.every(Number.isFinite)) throw new Error("Há respostas inválidas no perfil.");
  // DecisionTreeClassifier converte as entradas para float32 antes de prever.
  return Float32Array.from(valores);
}

export function decodificar(buffer) {
  const cabecalho = new Uint32Array(buffer, 0, 4);
  const [t, n, l, p] = cabecalho;
  let posicao = 16;
  const ler = (Tipo, quantidade) => {
    posicao = Math.ceil(posicao / 8) * 8;
    const vetor = new Tipo(buffer, posicao, quantidade);
    posicao += quantidade * Tipo.BYTES_PER_ELEMENT;
    return vetor;
  };
  return {raizes: ler(Uint32Array, t), atributos: ler(Uint8Array, n),
    limites: ler(Uint16Array, n), referencias: ler(Uint32Array, n),
    limiares: ler(Float64Array, l), folhas: ler(Float64Array, p * 3)};
}

function folha(arvore, raiz, entrada) {
  let no = raiz;
  while (arvore.atributos[no] !== 255) {
    no = entrada[arvore.atributos[no]] <= arvore.limiares[arvore.limites[no]]
      ? no + 1 : arvore.referencias[no];
  }
  return 3 * arvore.referencias[no];
}

function maior(valores) {
  // Em empate, sklearn escolhe a primeira classe na ordem [0, 1, 2].
  let indice = 0;
  for (let i = 1; i < valores.length; i++) if (valores[i] > valores[indice]) indice = i;
  return indice;
}

export function prever(modelo, entrada) {
  const totais = [0, 0, 0];
  let contador = 0;
  for (const parte of modelo.dados) {
    for (const raiz of parte.raizes) {
      const inicio = folha(parte, raiz, entrada);
      if (modelo.tipo === "adaboost") {
        const classe = maior(parte.folhas.subarray(inicio, inicio + 3));
        const peso = modelo.pesos[contador];
        for (let c = 0; c < 3; c++) totais[c] += c === classe ? peso : -peso / 2;
      } else {
        for (let c = 0; c < 3; c++) totais[c] += parte.folhas[inicio + c];
      }
      contador++;
    }
  }
  if (contador !== modelo.arvores) throw new Error("Modelo incompleto. Recarregue a página.");
  let probabilidades;
  if (modelo.tipo === "adaboost") {
    const pesoTotal = modelo.pesos.reduce((a, b) => a + b, 0);
    const escores = totais.map(v => v / pesoTotal / 2);
    const maximo = Math.max(...escores);
    const exponenciais = escores.map(v => Math.exp(v - maximo));
    const soma = exponenciais.reduce((a, b) => a + b, 0);
    probabilidades = exponenciais.map(v => v / soma);
  } else {
    probabilidades = totais.map(v => v / contador);
  }
  return {classe: maior(totais), probabilidades};
}

export async function carregarParte(descricao, urlBase) {
  const resposta = await fetch(new URL(descricao.arquivo, urlBase));
  if (!resposta.ok) throw new Error("Não foi possível baixar os modelos. Tente novamente.");
  const bytes = await resposta.arrayBuffer();
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), b => b.toString(16).padStart(2, "0")).join("");
  if (hash !== descricao.sha256) throw new Error("Arquivo do modelo incompleto ou alterado. Recarregue a página.");
  if (!globalThis.DecompressionStream) throw new Error("Use uma versão recente do Chrome, Edge, Firefox ou Safari.");
  const fluxo = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return decodificar(await new Response(fluxo).arrayBuffer());
}
