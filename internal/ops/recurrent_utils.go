package ops

import (
	"fmt"

	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

// SequenceProcessDirection is the direction in which a sequential input is processed.
// We can process sequential inputs forward (from first to last), in reverse (from
// last to first) or bidirectional (which is both forward and reverse added together).
type SequenceProcessDirection string

const (
	Forward       SequenceProcessDirection = "forward"
	Reverse       SequenceProcessDirection = "reverse"
	Bidirectional SequenceProcessDirection = "bidirectional"
)

// These constants define attributes that are applicable to GRU, LSTM and RNN operators.
const (
	ActivationAlphaAttr = "activation_alpha"
	ActivationBetaAttr  = "activation_beta"
	ActivationsAttr     = "activations"
	ClipAttr            = "clip"
	DirectionAttr       = "direction"
	HiddenSizeAttr      = "hidden_size"
	LayoutAttr          = "layout"
)

// The layouts of the inputs and outputs of a recurrent operator, as set by the 'layout'
// attribute that exists since opset 14.
const (
	// TimeMajorLayout is the default layout: X is [seq_length, batch_size, input_size],
	// Y is [seq_length, num_directions, batch_size, hidden_size] and the states are
	// [num_directions, batch_size, hidden_size].
	TimeMajorLayout = 0
	// BatchMajorLayout puts the batch first: X is [batch_size, seq_length, input_size],
	// Y is [batch_size, seq_length, num_directions, hidden_size] and the states are
	// [batch_size, num_directions, hidden_size].
	BatchMajorLayout = 1

	// minLayoutVersion is the first opset version with the 'layout' attribute.
	minLayoutVersion = 14

	// The ranks of input X (and of the states) and of output Y of a recurrent operator.
	recurrentInputRank  = 3
	recurrentOutputRank = 4
)

// ParseRecurrentLayout reads the 'layout' attribute of a recurrent operator.
func ParseRecurrentLayout(attr *onnx.AttributeProto, operator Operator) (int, error) {
	if operator.Version() < minLayoutVersion {
		return 0, ErrInvalidAttribute(attr.GetName(), operator)
	}

	layout := int(attr.GetI())
	if layout != TimeMajorLayout && layout != BatchMajorLayout {
		return 0, ErrUnsupportedAttribute(attr.GetName(), operator)
	}

	return layout, nil
}

// RecurrentInputsToTimeMajor converts input X and the initial states of a recurrent
// operator from the given layout to the time major layout. States that are nil stay nil.
// Tensors with an unexpected rank are returned as they are, so that
// ValidateRecurrentInputs reports them.
func RecurrentInputsToTimeMajor(layout int, X *tensor.Tensor, states ...*tensor.Tensor) (*tensor.Tensor, []*tensor.Tensor, error) {
	if layout != BatchMajorLayout {
		return X, states, nil
	}

	swapped := make([]*tensor.Tensor, 0, len(states)+1)

	for _, t := range append([]*tensor.Tensor{X}, states...) {
		if t != nil && t.Rank() == recurrentInputRank {
			var err error

			t, err = Transpose(t, 1, 0, 2)
			if err != nil {
				return nil, nil, err
			}
		}

		swapped = append(swapped, t)
	}

	return swapped[0], swapped[1:], nil
}

// RecurrentOutputsToLayout converts the outputs of a recurrent operator, output Y followed
// by the final states, from the time major layout to the given layout.
func RecurrentOutputsToLayout(layout int, outputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	if layout != BatchMajorLayout {
		return outputs, nil
	}

	converted := make([]*tensor.Tensor, len(outputs))

	for i, output := range outputs {
		var err error

		if output.Rank() == recurrentOutputRank {
			converted[i], err = Transpose(output, 2, 0, 1, 3)
		} else {
			converted[i], err = Transpose(output, 1, 0, 2)
		}

		if err != nil {
			return nil, err
		}
	}

	return converted, nil
}

// RecurrentDims are the dimensions of the input of a recurrent operator.
type RecurrentDims struct {
	SeqLength int
	BatchSize int
	InputSize int
}

// ValidateRecurrentInputs checks the shapes and data types of the inputs of a recurrent
// operator (RNN, GRU or LSTM) with nGates gates per direction, and returns the dimensions
// of input X. The optional inputs B and initialH may be nil.
func ValidateRecurrentInputs(X, W, R, B, initialH *tensor.Tensor, nGates, hiddenSize int) (RecurrentDims, error) {
	if X.Rank() != 3 {
		return RecurrentDims{}, fmt.Errorf("%w: X must have shape [seq_length, batch_size, input_size], got %v", ErrInvalidShape, X.Shape())
	}

	dims := RecurrentDims{SeqLength: X.Shape()[0], BatchSize: X.Shape()[1], InputSize: X.Shape()[2]}

	expected := []struct {
		name  string
		t     *tensor.Tensor
		shape tensor.Shape
	}{
		{"W", W, tensor.Shape{1, nGates * hiddenSize, dims.InputSize}},
		{"R", R, tensor.Shape{1, nGates * hiddenSize, hiddenSize}},
		{"B", B, tensor.Shape{1, 2 * nGates * hiddenSize}},
		{"initial_h", initialH, tensor.Shape{1, dims.BatchSize, hiddenSize}},
	}

	for _, input := range expected {
		if input.t == nil {
			continue
		}

		if !input.t.Shape().Equal(input.shape) {
			return RecurrentDims{}, fmt.Errorf("%w: %s must have shape %v, got %v", ErrInvalidShape, input.name, input.shape, input.t.Shape())
		}

		if input.t.DataType() != X.DataType() {
			return RecurrentDims{}, ErrDataTypeMismatch(X.DataType(), input.t.DataType())
		}
	}

	return dims, nil
}

// RecurrentBiases returns the input (Wb) and recurrent (Rb) biases from bias tensor B, or
// zeros when B is nil.
func RecurrentBiases[T FloatType](B *tensor.Tensor, nGates, hiddenSize int) (wb, rb []T) {
	size := nGates * hiddenSize

	if B == nil {
		zeros := make([]T, size)

		return zeros, zeros
	}

	biases := tensor.Data[T](B)

	return biases[:size], biases[size : 2*size]
}

// InitialState returns a copy of the initial state of a recurrent operator, or zeros when
// the initial state is nil.
func InitialState[T FloatType](initial *tensor.Tensor, size int) []T {
	state := make([]T, size)
	if initial != nil {
		copy(state, tensor.Data[T](initial))
	}

	return state
}
