class Neuron {
    constructor(inputs) {
        this.weights = new Array(inputs).fill(0).map(() => Math.random() * 2 - 1);
        this.bias = Math.random() * 2 - 1;
    }

    // Sigmoid activation function
    activate(x) {
        return 1 / (1 + Math.exp(-x));
    }

    // Calculate output for a given input vector
    feedforward(inputs) {
        let sum = inputs.reduce((acc, val, i) => acc + val * this.weights[i], 0);
        sum += this.bias;
        return this.activate(sum);
    }
}

class NeuralNetwork {
    constructor(inputNodes, hiddenNodes, outputNodes) {
        this.inputNodes = inputNodes;
        this.hiddenNodes = hiddenNodes;
        this.outputNodes = outputNodes;

        // Create hidden layer neurons
        this.hiddenLayer = [];
        for (let i = 0; i < hiddenNodes; i++) {
            this.hiddenLayer.push(new Neuron(inputNodes));
        }

        // Create output layer neurons
        this.outputLayer = [];
        for (let i = 0; i < outputNodes; i++) {
            this.outputLayer.push(new Neuron(hiddenNodes));
        }
    }

    // Predict output for given inputs
    predict(inputs) {
        // Calculate hidden layer outputs
        const hiddenOutputs = this.hiddenLayer.map(neuron => neuron.feedforward(inputs));

        // Calculate final output
        const finalOutputs = this.outputLayer.map(neuron => neuron.feedforward(hiddenOutputs));

        return finalOutputs;
    }
}

// --- Example Usage ---

// Define network structure: 2 input nodes, 3 hidden nodes, 1 output node
const network = new NeuralNetwork(2, 3, 1);

// Example input data (e.g., features for a simple prediction)
const inputData = [0.5, 0.8];

// Get prediction from the network
const prediction = network.predict(inputData);

console.log(`Input: [${inputData.join(', ')}]`);
console.log(`Prediction: ${prediction[0].toFixed(4)}`);

// This is a very basic feedforward network. Training (backpropagation) is needed for learning.
// The weights and biases are randomly initialized, so predictions will vary.
