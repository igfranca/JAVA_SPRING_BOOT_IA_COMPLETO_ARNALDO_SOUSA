package com.ia.ml.weka;

// =========================
// ETAPA 1: IMPORTACAO DE BIBLIOTECAS
// =========================

import weka.classifiers.Classifier; // Interface que define metodos obrigatorios para algoritmos de classificacao
import weka.classifiers.trees.J48; // Algoritmo decisao que aprende a responder: "e' fraude? sim ou nao"

import weka.core.Attribute; // Representa uma coluna dos dados (ex: "valor", "origem")
import weka.core.Instance; // Representa uma linha de dados (como uma linha do Excel)
import weka.core.DenseInstance; // Representa uma linha completa de dados (com valores reais)
import weka.core.Instances; // O conjunto completo de dados (como uma planilha)

//Ferramentas de log usadas para ocultar avisos do Weka (nao afetam o funcionamento do codigo)
import java.util.logging.Level;  // Controla o nivel de importancia dos avisos exibidos
import java.util.logging.Logger; // Usado para configurar o sistema de logs do Java

import java.util.ArrayList;

public class DeteccaoDeFraudeBancaria {

  private Classifier classificador; // Modelo de classificacao utilizado
  private Instances dadosTreinamento; // Conjunto de dados usado para treinar o modelo

  // Atributos do nosso conjunto de dados
  private Attribute atributoValor;
  private Attribute atributoOrigem;
  private Attribute atributoFraude;

  // =========================
  // ETAPA 2: DEFINICAO DOS ATRIBUTOS (colunas da "planilha")
  // =========================
  public void etapa2_definirAtributos() {
    atributoValor = new Attribute("valor"); // valor da transacao

    ArrayList<String> valoresOrigem = new ArrayList<>();
    valoresOrigem.add("internacional");
    valoresOrigem.add("nacional");
    atributoOrigem = new Attribute("origem", valoresOrigem); // origem da transacao

    ArrayList<String> valoresFraude = new ArrayList<>();
    valoresFraude.add("nao");
    valoresFraude.add("sim");
    atributoFraude = new Attribute("fraude", valoresFraude); // rotulo: se e fraude ou nao

    ArrayList<Attribute> atributos = new ArrayList<>();
    atributos.add(atributoValor);
    atributos.add(atributoOrigem);
    atributos.add(atributoFraude);

    // =========================
    // ETAPA 3: CRIACAO DO DATASET (estrutura base da planilha)
    // =========================

    // Cria o dataset chamado "transacoes" com os atributos definidos. Comeca vazio (0 linhas).
    dadosTreinamento = new Instances("transacoes", atributos, 0);

    // Define o ultimo atributo ("fraude") como a classe alvo para a previsao.
    dadosTreinamento.setClassIndex(dadosTreinamento.numAttributes() - 1);
  }

  // Metodo auxiliar para criar e adicionar uma nova transacao ao dataset de treino
  /* Significa que aqui sera criada uma nova instancia de dados (uma linha),
   * com a mesma quantidade de colunas (atributos) do dataset dadosTreinamento.
   * E como criar uma nova linha em branco em uma planilha, onde voce ainda vai
   * preencher as colunas: valor, origem e fraude.
   */
  private void adicionarTransacao(double valor, String origem, String fraude) {
    Instance instancia = new DenseInstance(dadosTreinamento.numAttributes());

    // setDataset(...) e uma configuracao obrigatoria que diz a instancia:
    // "Voce vai seguir a mesma estrutura do dataset - os mesmos atributos,
    // na mesma ordem e com os mesmos tipos de dados."
    instancia.setDataset(dadosTreinamento);

    instancia.setValue(atributoValor,  valor);
    instancia.setValue(atributoOrigem,  origem);
    instancia.setValue(atributoFraude,  fraude);
    dadosTreinamento.add(instancia);
  }

  // =========================
  // ETAPA 4: ADICAO DE EXEMPLOS (dados de treino para o modelo aprender)
  // =========================
  public void etapa4_adicionarExemplos() {
    // Exemplos de transacoes FRAUDULENTAS (valores altos + origem internacional)
    adicionarTransacao(5000, "internacional", "sim");
    adicionarTransacao(10000, "internacional", "sim");
    adicionarTransacao(7500, "internacional", "sim");
    adicionarTransacao(8000, "internacional", "sim");

    // Exemplos de transacoes NORMAIS (valores baixos + origem nacional)
    adicionarTransacao(200, "nacional", "nao");
    adicionarTransacao(150, "nacional", "nao");
    adicionarTransacao(300, "nacional", "nao");
    adicionarTransacao(400, "nacional", "nao");
    adicionarTransacao(1200, "nacional", "nao");
    adicionarTransacao(900, "nacional", "nao");

    // Exemplos adicionais:
    // Transacoes com valores medios/altos em territorio nacional
    // Pode ser usado para demonstrar variacao ou desafiar o modelo:
    adicionarTransacao(1000, "nacional", "sim");
    adicionarTransacao(1500, "nacional", "sim");
    adicionarTransacao(20000, "nacional", "sim");
  }

  // =========================
  // ETAPA 5: TREINAMENTO DO MODELO
  // =========================
  public void etapa5_treinarModelo() throws Exception {
    classificador = new J48(); // Cria o modelo decisao chamado J48 (metodo matematico)
    classificador.buildClassifier(dadosTreinamento); // Treina o modelo com os dados fornecidos
  }

  // =========================
  // ETAPA 6: CLASSIFICACAO DE NOVAS TRANSACOES
  // =========================
  public String classificarTransacao(double valor, String origem) throws Exception {
    // Cria uma nova transacao para prever se e fraude ou nao
    Instance novaInstancia = new DenseInstance(dadosTreinamento.numAttributes());
    novaInstancia.setDataset(dadosTreinamento);
    novaInstancia.setValue(atributoValor,  valor);
    novaInstancia.setValue(atributoOrigem,  origem);

    // Pedir para o classificador prever se a nova transacao e fraude ou nao
    // O resultado sera 0.0 (nao e fraude) ou 1.0 (e fraude), conforme o treinamento
    double previsao = classificador.classifyInstance(novaInstancia);
    /*Obs.: classifyInstance retona numero decimal porque usa o mesmo metodo para prever classes e numeros.*/

    // Transforma o numero previsto em texto (ex: 0  "nao", 1  "sim") e monta a resposta final
    return "Fraude: " + dadosTreinamento.classAttribute().value((int) previsao);
  }

  // =========================
  // TESTE COMPLETO DO PROCESSO DE ML
  // =========================
  public static void main(String[] args) {
    // Oculta avisos sobre bibliotecas nativas (nao afetam o funcionamento)
    Logger.getLogger("com.github.fommil.netlib").setLevel(Level.SEVERE);

    // Criacao do detector
    DeteccaoDeFraudeBancaria detector = new DeteccaoDeFraudeBancaria();

    try {
      // =========================
      // ETAPA 2 - Definir atributos
      detector.etapa2_definirAtributos();

      // ETAPA 4 - Adicionar exemplos
      detector.etapa4_adicionarExemplos();

      // ETAPA 5 - Treinar modelo
      detector.etapa5_treinarModelo();

      // ETAPA 6 - Classificar novas transacoes
      String resultado1 = detector.classificarTransacao(5000, "internacional");
      String resultado2 = detector.classificarTransacao(200, "nacional");
      String resultado3 = detector.classificarTransacao(10000, "internacional");
      String resultado4 = detector.classificarTransacao(150, "nacional");
      String resultado5 = detector.classificarTransacao(7500, "internacional");
      String resultado6 = detector.classificarTransacao(1250, "nacional");
      String resultado7 = detector.classificarTransacao(8000, "internacional");
      String resultado8 = detector.classificarTransacao(1200, "nacional");
      String resultado9 = detector.classificarTransacao(1500, "nacional");
      String resultado10 = detector.classificarTransacao(1600, "nacional");

      // Impressao dos resultados
      System.out.println("Teste 1: " + resultado1);
      System.out.println("Teste 2: " + resultado2);
      System.out.println("Teste 3: " + resultado3);
      System.out.println("Teste 4: " + resultado4);
      System.out.println("Teste 5: " + resultado5);
      System.out.println("Teste 6: " + resultado6);
      System.out.println("Teste 7: " + resultado7);
      System.out.println("Teste 8: " + resultado8);

      System.out.println("Teste 9: " + resultado9);
      System.out.println("Teste 10: " + resultado10);

    } catch (Exception e) {
      System.err.println("Erro ao classificar a transacao: " + e.getMessage());
    }
  }
}