import {carregarParte, prepararEntrada, prever} from "./inferencia.js";

let carregamento;
async function carregar() {
  const resposta = await fetch(new URL("manifesto.json", import.meta.url));
  if (!resposta.ok) throw new Error("Não foi possível carregar a configuração dos modelos.");
  const manifesto = await resposta.json();
  const total = manifesto.modelos.reduce((soma, m) => soma + m.partes.length, 0);
  let concluidas = 0;
  for (const modelo of manifesto.modelos) {
    modelo.dados = [];
    // Baixa em pequenos grupos, limitando memória e conexões simultâneas.
    for (let i = 0; i < modelo.partes.length; i += 3) {
      const partes = await Promise.all(modelo.partes.slice(i, i + 3).map(p => carregarParte(p, import.meta.url)));
      modelo.dados.push(...partes);
      concluidas += partes.length;
      self.postMessage({tipo: "progresso", valor: Math.round(100 * concluidas / total)});
    }
  }
  return manifesto;
}

self.onmessage = async ({data}) => {
  try {
    carregamento ||= carregar().catch(erro => {carregamento = null; throw erro;});
    const manifesto = await carregamento;
    const entrada = prepararEntrada(data.respostas, manifesto.preparacao);
    const resultados = manifesto.modelos.map(modelo => ({chave: modelo.chave, nome: modelo.nome,
      classe: prever(modelo, entrada).classe, f1: modelo.f1_macro_teste}));
    self.postMessage({tipo: "resultado", id: data.id, resultados});
  } catch (erro) {
    self.postMessage({tipo: "erro", id: data.id, mensagem: erro.message});
  }
};
