// Valores correspondem às categorias originais, sem reaproveitar os códigos
// binários do projeto antigo. "?" representa ausência antes do pipeline.
const desconhecido = ["?", "Não sei / prefiro não responder"];
const simNao = [[1, "Sim"], [2, "Não"], desconhecido];
const naoSim = [[2, "Sim"], [1, "Não"], desconhecido];
const enumerar = textos => textos.map((texto, i) => [i + 1, texto]);
// Mesmos limites PNAD 2023 do simulador anterior, agora em renda mensal.
const limitesRenda = [900, 1402, 2200, 2998, 5700, 13413];
const reais = v => new Intl.NumberFormat("pt-BR", {style: "currency", currency: "BRL", maximumFractionDigits: 0}).format(v);
const rendas = Array.from({length: 7}, (_, i) => [i + 1, i === 0 ? `Menos de ${reais(limitesRenda[0])}`
  : i === 6 ? `${reais(limitesRenda[5])} ou mais` : `${reais(limitesRenda[i - 1])} a menos de ${reais(limitesRenda[i])}`]);

export const grupos = [
  {titulo: "Perfil", descricao: "Categorias para participantes com 18 anos ou mais.", campos: [
    {nome: "_AGEG5YR", pergunta: "Qual é sua faixa etária?", opcoes: [...enumerar(["18 a 24 anos", "25 a 29 anos", "30 a 34 anos", "35 a 39 anos", "40 a 44 anos", "45 a 49 anos", "50 a 54 anos", "55 a 59 anos", "60 a 64 anos", "65 a 69 anos", "70 a 74 anos", "75 a 79 anos", "80 anos ou mais"]), desconhecido]},
    {nome: "_SEX", pergunta: "Qual é o sexo registrado?", opcoes: [[1, "Masculino"], [2, "Feminino"]], ajuda: "Categorias disponíveis na base original utilizada no projeto."},
    {nome: "_EDUCAG", pergunta: "Qual é sua escolaridade?", opcoes: [...enumerar(["Ensino médio incompleto", "Ensino médio completo", "Superior ou técnico incompleto", "Superior ou técnico completo"]), desconhecido]},
    {nome: "_INCOMG1", pergunta: "Qual é a renda mensal total do seu domicílio?", opcoes: [...rendas, desconhecido], ajuda: "Some a renda mensal habitual dos moradores. Faixas aproximadas adaptadas da PNAD 2023, sem validação para o Brasil."},
  ]},
  {titulo: "Histórico e saúde atual", descricao: "Responda considerando o perfil que você deseja simular.", campos: [
    {nome: "Peso", pergunta: "Qual é seu peso em quilogramas?", tipo: "number", min: 1, max: 700, step: .01, placeholder: "Ex.: 72,5"},
    {nome: "Altura", pergunta: "Qual é sua altura em centímetros?", tipo: "number", min: 50, max: 250, step: .1, placeholder: "Ex.: 170"},
    {nome: "_RFHYPE6", pergunta: "Já recebeu informação de que tem pressão alta?", opcoes: naoSim, ajuda: "Considere pressão alta fora da gestação."},
    {nome: "_RFCHOL3", pergunta: "Já recebeu informação de que tem colesterol alto?", opcoes: naoSim},
    {nome: "_MICHD", pergunta: "Já teve doença coronariana ou infarto?", opcoes: simNao},
    {nome: "CVDSTRK3", pergunta: "Já teve AVC (derrame)?", opcoes: simNao},
    {nome: "DIFFWALK", pergunta: "Tem dificuldade séria para caminhar ou subir escadas?", opcoes: simNao},
    {nome: "GENHLTH", pergunta: "Como avalia sua saúde em geral?", opcoes: [...enumerar(["Excelente", "Muito boa", "Boa", "Regular", "Ruim"]), desconhecido]},
    {nome: "MENTHLTH", pergunta: "Em quantos dos últimos 30 dias você não se sentiu bem emocionalmente?", tipo: "number", min: 0, max: 30, step: 1, placeholder: "De 0 a 30", ajuda: "Considere estresse, tristeza ou outros problemas emocionais. Se não houve nenhum dia, informe 0."},
    {nome: "PHYSHLTH", pergunta: "Em quantos dos últimos 30 dias você não se sentiu bem fisicamente?", tipo: "number", min: 0, max: 30, step: 1, placeholder: "De 0 a 30", ajuda: "Considere dias com doença, dor ou lesão. Se não houve nenhum dia, informe 0."},
  ]},
  {titulo: "Hábitos e acesso à saúde", descricao: "Último grupo antes de comparar os modelos.", campos: [
    {nome: "EXERANY2", pergunta: "Fez atividade física fora do trabalho nos últimos 30 dias?", opcoes: simNao},
    {nome: "SMOKE100", pergunta: "Já fumou pelo menos 100 cigarros ao longo da vida?", opcoes: simNao},
    {nome: "HasHealthcare", pergunta: "Você tem alguma cobertura de saúde?", opcoes: [[1, "Sim"], [0, "Não"], desconhecido], ajuda: "Por exemplo, plano, seguro ou programa de assistência. O conceito da base dos EUA tem equivalência limitada no Brasil."},
    {nome: "MEDCOST1", pergunta: "Deixou de consultar um médico por custo nos últimos 12 meses?", opcoes: simNao},
    {nome: "_CHOLCH3", pergunta: "Quando foi seu último exame de colesterol?", opcoes: [[1, "Nos últimos cinco anos"], [2, "Há mais de cinco anos"], [3, "Nunca fiz esse exame"], desconhecido]},
  ]},
];

export function converterRespostas(formulario) {
  const respostas = {};
  for (const campo of grupos.flatMap(g => g.campos)) {
    if (["Peso", "Altura"].includes(campo.nome)) continue;
    // Sem exame, a pesquisa registra o colesterol alto como não informado.
    const texto = campo.nome === "_RFCHOL3" && formulario._CHOLCH3 === "3" ? "?" : formulario[campo.nome];
    if (texto === "" || texto === undefined) throw new Error("Responda a todas as perguntas antes de continuar.");
    const valor = texto === "?" ? null : Number(texto);
    if (campo.opcoes ? !campo.opcoes.some(([v]) => String(v) === texto)
      : !Number.isFinite(valor) || valor < campo.min || valor > campo.max || !Number.isInteger(valor)) {
      throw new Error(`Confira a resposta: ${campo.pergunta}`);
    }
    respostas[campo.nome] = valor;
  }
  const peso = Number(formulario.Peso), altura = Number(formulario.Altura);
  if (!Number.isFinite(peso) || peso < 1 || peso > 700 || !Number.isFinite(altura) || altura < 50 || altura > 250) {
    throw new Error("Confira o peso em quilogramas e a altura em centímetros.");
  }
  respostas.BMI = Math.round(peso / (altura / 100) ** 2 * 100) / 100;
  return respostas;
}

export const exemplo = {_AGEG5YR: "8", _SEX: "2", _EDUCAG: "3", _INCOMG1: "4", Peso: "76", Altura: "165",
  _RFHYPE6: "2", _RFCHOL3: "1", _MICHD: "2", CVDSTRK3: "2", DIFFWALK: "2", GENHLTH: "3",
  MENTHLTH: "3", PHYSHLTH: "2", EXERANY2: "1", SMOKE100: "2", HasHealthcare: "1", MEDCOST1: "2", _CHOLCH3: "1"};
