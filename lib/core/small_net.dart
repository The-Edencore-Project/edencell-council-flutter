import 'dart:math';

class SmallNet {
  final int nIn;
  final int nHid;
  final int nOut;

  late List<List<double>> W1;
  late List<double> B1;
  late List<double> W2;
  late double B2;

  double lr = 0.6;
  double loss = 1.0;
  List<double> lossHist = [];
  int epoch = 0;
  int correct = 0;
  int total = 0;
  double lastOut = 0.0;

  final Random _rng;

  SmallNet({int seed = 0, this.nIn = 2, this.nHid = 2, this.nOut = 1})
      : _rng = Random(seed) {
    W1 = List.generate(nIn, (_) => List.generate(nHid, (_) => _rng.nextDouble() * 1.6 - 0.8));
    B1 = List.filled(nHid, 0.0);
    W2 = List.generate(nHid, (_) => _rng.nextDouble() * 1.6 - 0.8);
    B2 = 0.0;
  }

  double sigmoid(double x) {
    if (x < -60) return 0.0;
    if (x > 60) return 1.0;
    return 1.0 / (1.0 + exp(-x));
  }

  (List<double> hidden, double output) forward(List<double> x) {
    final h = <double>[];
    for (var j = 0; j < nHid; j++) {
      var z = B1[j];
      for (var i = 0; i < nIn; i++) {
        z += x[i] * W1[i][j];
      }
      h.add(sigmoid(z));
    }
    var z2 = B2;
    for (var j = 0; j < nHid; j++) {
      z2 += h[j] * W2[j];
    }
    return (h, sigmoid(z2));
  }

  double step(List<double> x, double y) {
    final (h, o) = forward(x);
    final dOut = (o - y) * o * (1 - o);
    final dHid = <double>[];
    for (var j = 0; j < nHid; j++) {
      dHid.add(dOut * W2[j] * h[j] * (1 - h[j]));
    }
    for (var j = 0; j < nHid; j++) {
      W2[j] -= lr * dOut * h[j];
    }
    B2 -= lr * dOut;
    for (var i = 0; i < nIn; i++) {
      for (var j = 0; j < nHid; j++) {
        W1[i][j] -= lr * dHid[j] * x[i];
      }
    }
    for (var j = 0; j < nHid; j++) {
      B1[j] -= lr * dHid[j];
    }
    final pred = o > 0.5 ? 1 : 0;
    final yInt = y > 0.5 ? 1 : 0;
    correct += pred == yInt ? 1 : 0;
    total++;
    lastOut = o;
    final lossVal = pow(o - y, 2).toDouble();
    loss = loss * 0.98 + lossVal * 0.02;
    lossHist.add(loss);
    if (lossHist.length > 400) {
      lossHist = lossHist.sublist(lossHist.length - 400);
    }
    epoch++;
    return lossVal;
  }

  double get accuracy => total == 0 ? 0.0 : correct / total * 100.0;
}
