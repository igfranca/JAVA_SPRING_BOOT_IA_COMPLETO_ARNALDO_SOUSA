package com.ia.ml.weka;

import weka.classifiers.Classifier;
import weka.classifiers.trees.J48;

import weka.core.Attribute;
import weka.core.Instance;
import weka.core.DenseInstance;
import weka.core.Instances;

import java.util.logging.Level;
import java.util.logging.Logger;

import java.util.ArrayList;

public class DeteccaoDeFraudeBancaria {

  private Classifier classificador; // Modelo de classificação utilizando
  private Instances dadosTreinamento; // Conjunto de dados usado para treinar o modelo

  // Atributos do nosso conjunto de dados
  private Attribute atributoValor;
  private Attribute atributoOrigem;
  private Attribute atributoFraude;


  // Definição dos atributos
  public void etapa2_definirAtributos() {
    atributoValor = new Attribute("valor");

    ArrayList<String> valoresOrigem = new ArrayList<>();
    valoresOrigem.add("internacional");
    valoresOrigem.add("nacional");
    atributoOrigem = new Attribute("origem", valoresOrigem);

    ArrayList<String> valoresFraude = new ArrayList<>();
    valoresFraude.add("nao");
    valoresFraude.add("sim");
    atributoFraude = new Attribute("fraude", valoresFraude);

    ArrayList<String> atributos = new ArrayList<>();
    atributos.add(atributoValor);
    atributos.add(atributoOrigem);
    atributos.add(atributoFraude);


  // ========================================================
  // ETAPA 3: CRIAÇÃO DO DATASET (estrutura base da planilha)
  // ========================================================

  // Cria o dataset chamado "transações" com os atributos definidos. Começa vazio (0 linhas)'
    dadosTreinamento = new Instances("transacoes", atributos, 0);

  // Define o último atributo ("fraude") como a classe alvo para a precisão
    dadosTreinamento.setClassIndex(dadosTreinamento.numAttributes() - 1));
  }

  /**
   * Metodo auxiliar para criar e adicionar uma nova transação ao dataset de treino
   * Significa que aqui será criada uma nova instância de dados (uma linha)
   * com a mesma quantidade de colunas (atributos) do dataset dadosTreinamento.
   * E como criar uma nova linha em branco em uma planilha, onde você ainda vai
   * preencher as colunas: valor, origem e fraude
   */

  private void adicionarTransacao(double valor, String origem, String fraude) {
    Instance instancia = new DenseInstance(dadosTreinamento.numAttributes());
    instancia.setDataset(dadosTreinamento);
    instancia.setValue(atributoValor, valor);
    instancia.setValue(atributoValor, origem);
    instancia.setValue(atributoValor, fraude);
    dadosTreinamento.add(instancia);
  }

  // ========================================================
  // ETAPA 4: ADIÇÃO DE EXEMPLOS (dados de treino para o modelo aprender)
  // ========================================================
  public void etapa4_adicionarExemplos() {
    // Exemplos de transações FRAUDULENTAS (valores altos + origem internacional)
    adicionarTransacao(5000, "internacional", "sim");
    adicionarTransacao(10000, "internacional", "sim");
    adicionarTransacao(7500, "internacional", "sim");
    adicionarTransacao(8000, "internacional", "sim");

    // Exemplos de transações NORMAIS (valores baixos + origem nacional)
    adicionarTransacao(200, "nacional", "não");
    adicionarTransacao(150, "nacional", "não");
    adicionarTransacao(300, "nacional", "não");
    adicionarTransacao(400, "nacional", "não");

    // Exemplos adicionais:
    // Transações com valores médios/altos em território nacional
    // Pode ser usado para demonstrar variação ou desafiar o modelo

    // adicionarTransação(1000, "nacional", "sim");
    // adicionarTransação(1500, "nacional", "sim");
    // adicionarTransação(20000, "nacional", "sim");
  }

  // ========================================================
  // ETAPA 5: TREINAMENTO DO MODELO
  // ========================================================
  public void etapa5_treinarModelo() throws Exception {
    classificador = new J48();
    classificador.buildClassifier(dadosTreinamento);
  }









}



























































































