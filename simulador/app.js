import {grupos, converterRespostas, exemplo} from "./perguntas.js";

const $ = id => document.getElementById(id);
const formulario = $("perfil"), resultado = $("resultado"), andamento = $("andamento");
let worker, solicitacao = 0, revisao = 0, revisaoEnviada = 0;
let ocupado = false;
const classes = ["Sem diabetes", "Pré-diabetes", "Diabetes"];

for (const grupo of grupos) {
  const fieldset = document.createElement("fieldset");
  const legend = document.createElement("legend");
  legend.textContent = grupo.titulo;
  const descricao = document.createElement("p");
  descricao.className = "descricao-grupo";
  descricao.textContent = grupo.descricao;
  const grade = document.createElement("div");
  grade.className = "grid";
  for (const config of grupo.campos) {
    const div = document.createElement("div");
    div.className = "campo";
    const label = document.createElement("label");
    label.htmlFor = config.nome;
    label.textContent = config.pergunta;
    const campo = document.createElement(config.opcoes ? "select" : "input");
    campo.id = campo.name = config.nome;
    campo.required = true;
    if (config.opcoes) {
      campo.add(new Option("Selecione uma resposta", "", true, true));
      for (const [valor, texto] of config.opcoes) campo.add(new Option(texto, valor));
    } else {
      for (const nome of ["min", "max", "step", "placeholder"]) campo[nome] = config[nome];
      campo.type = config.tipo;
      campo.inputMode = config.step < 1 ? "decimal" : "numeric";
    }
    div.append(label, campo);
    if (config.ajuda) {
      const ajuda = document.createElement("small");
      ajuda.id = `ajuda-${config.nome}`;
      ajuda.textContent = config.ajuda;
      campo.setAttribute("aria-describedby", ajuda.id);
      div.append(ajuda);
    }
    grade.append(div);
  }
  fieldset.append(legend, descricao, grade);
  if (grupo.campos.some(c => c.nome === "Peso")) {
    const imc = document.createElement("output");
    imc.id = "imc";
    imc.className = "imc";
    imc.htmlFor = "Peso Altura";
    imc.textContent = "Seu IMC aparecerá aqui após preencher peso e altura.";
    fieldset.append(imc);
  }
  $("perguntas").append(fieldset);
}

function fecharComparacao() {
  $("comparacao").hidden = true;
  $("comparar").setAttribute("aria-expanded", "false");
  $("comparar").textContent = "Ver outros modelos";
}

function atualizarImc() {
  const peso = formulario.elements.Peso.valueAsNumber;
  const altura = formulario.elements.Altura.valueAsNumber;
  const valido = Number.isFinite(peso) && peso > 0 && Number.isFinite(altura) && altura > 0;
  $("imc").textContent = valido ? `IMC calculado: ${(peso / (altura / 100) ** 2).toLocaleString("pt-BR", {minimumFractionDigits: 2, maximumFractionDigits: 2})} kg/m²`
    : "Seu IMC aparecerá aqui após preencher peso e altura.";
}

function atualizarExame() {
  const campo = formulario.elements._RFCHOL3;
  const nunca = formulario.elements._CHOLCH3.value === "3";
  if (nunca && !campo.disabled) campo.value = "?";
  campo.disabled = nunca;
  campo.required = !nunca;
}

function invalidar() {
  revisao++;
  resultado.hidden = true;
  $("erro").hidden = true;
  fecharComparacao();
  atualizarImc();
  atualizarExame();
}

function terminar() {
  ocupado = false;
  $("prever").disabled = false;
  $("prever").textContent = "Ver previsão";
  andamento.hidden = true;
  formulario.setAttribute("aria-busy", "false");
}

function mostrarErro(mensagem) {
  terminar();
  $("erro").textContent = mensagem;
  $("erro").hidden = false;
}

function criarWorker() {
  const novo = new Worker(new URL("./worker.js", import.meta.url), {type: "module"});
  novo.onmessage = ({data}) => {
    if (data.tipo === "progresso") {
      $("progresso").value = data.valor;
      $("mensagem-andamento").textContent = `Preparando os três modelos… ${data.valor}%`;
      return;
    }
    if (data.id !== solicitacao) return;
    terminar();
    if (data.tipo === "erro") {
      mostrarErro(data.mensagem);
      return;
    }
    // Se o perfil mudou durante o carregamento, nunca mostra uma previsão antiga.
    if (revisao !== revisaoEnviada) {
      mostrarErro("As respostas mudaram. Clique em Ver previsão para avaliar o perfil atualizado.");
      return;
    }
    const principal = data.resultados.find(m => m.chave === "random_forest");
    $("titulo-resultado").textContent = classes[principal.classe];
    $("contexto-resultado").textContent = "Esta é a classe atribuída ao perfil pelo modelo com melhor F1 macro na validação do projeto.";
    for (const m of data.resultados.filter(m => m.chave !== "random_forest")) {
      $(`resultado-${m.chave}`).textContent = classes[m.classe];
    }
    $("concordancia").textContent = data.resultados.every(m => m.classe === principal.classe)
      ? "Os três modelos concordaram neste perfil. Essa concordância não confirma um diagnóstico."
      : "Os modelos discordaram neste perfil. A comparação mostra a incerteza da classificação.";
    fecharComparacao();
    resultado.hidden = false;
    resultado.focus({preventScroll: true});
    resultado.scrollIntoView({behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth", block: "start"});
  };
  novo.onerror = () => {
    novo.terminate();
    worker = null;
    mostrarErro("Não foi possível iniciar os modelos. Recarregue a página em um navegador atualizado e tente novamente.");
  };
  return novo;
}

formulario.addEventListener("submit", evento => {
  evento.preventDefault();
  if (ocupado || !formulario.reportValidity()) return;
  try {
    const respostas = converterRespostas(Object.fromEntries(new FormData(formulario)));
    $("erro").hidden = true;
    resultado.hidden = true;
    ocupado = true;
    revisaoEnviada = revisao;
    $("prever").disabled = true;
    $("prever").textContent = "Calculando…";
    formulario.setAttribute("aria-busy", "true");
    $("mensagem-andamento").textContent = "Preparando os três modelos…";
    andamento.hidden = false;
    worker ||= criarWorker();
    worker.postMessage({id: ++solicitacao, respostas});
  } catch (erro) {
    mostrarErro(erro.message);
  }
});

$("comparar").addEventListener("click", () => {
  const abrir = $("comparacao").hidden;
  $("comparacao").hidden = !abrir;
  $("comparar").setAttribute("aria-expanded", String(abrir));
  $("comparar").textContent = abrir ? "Ocultar outros modelos" : "Ver outros modelos";
});

formulario.addEventListener("input", invalidar);
formulario.addEventListener("change", invalidar);
formulario.addEventListener("reset", () => {
  if (worker) worker.terminate();
  worker = null;
  solicitacao++;
  terminar();
  setTimeout(invalidar, 0);
});
$("exemplo").addEventListener("click", () => {
  for (const [nome, valor] of Object.entries(exemplo)) formulario.elements[nome].value = valor;
  invalidar();
  formulario.scrollIntoView({behavior: "smooth", block: "start"});
});
