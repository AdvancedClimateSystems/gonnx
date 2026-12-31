package batchnormalization

import (
	"fmt"
	"math"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var batchNormalizationTypeConstraints = [][]tensor.DataType{
	{tensor.Float32, tensor.Float64},
	{tensor.Float32, tensor.Float64},
	{tensor.Float32, tensor.Float64},
	{tensor.Float32, tensor.Float64},
	{tensor.Float32, tensor.Float64},
}

const (
	nBatchNormalizationInputs = 5

	defaultEpsilon = 1e-5

	// The 'spatial' attribute exists up to opset 8, 'training_mode' since opset 14.
	maxSpatialVersion      = 8
	minTrainingModeVersion = 14
)

// BatchNormalization represents the ONNX batchnormalization operator. Only inference is
// supported: the input is normalized with the given mean and variance.
type BatchNormalization struct {
	ops.BaseOperator

	epsilon float32
}

// newBatchNormalization creates a new batchnormalization operator.
func newBatchNormalization(version int, typeConstraints [][]tensor.DataType) ops.Operator {
	return &BatchNormalization{
		BaseOperator: ops.NewBaseOperator(
			version,
			nBatchNormalizationInputs,
			nBatchNormalizationInputs,
			typeConstraints,
			"batchnormalization",
		),
		epsilon: defaultEpsilon,
	}
}

// Init initializes the batchnormalization operator.
func (b *BatchNormalization) Init(n *onnx.NodeProto) error {
	for _, attr := range n.GetAttribute() {
		switch {
		case attr.GetName() == "epsilon":
			b.epsilon = attr.GetF()
		case attr.GetName() == "momentum":
			// The momentum is only used to update the running mean and variance
			// while training.
		case attr.GetName() == "spatial" && b.Version() <= maxSpatialVersion:
			// Without 'spatial' the statistics are per element instead of per channel.
			if attr.GetI() != 1 {
				return ops.ErrUnsupportedAttribute(attr.GetName(), b)
			}
		case attr.GetName() == "training_mode" && b.Version() >= minTrainingModeVersion:
			if attr.GetI() != 0 {
				return ops.ErrUnsupportedAttribute(attr.GetName(), b)
			}
		default:
			return ops.ErrInvalidAttribute(attr.GetName(), b)
		}
	}

	return nil
}

// Apply applies the batchnormalization operator.
func (b *BatchNormalization) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	X := inputs[0]

	if X.Rank() < 1 {
		return nil, ops.ErrInvalidInput("X must have at least one dimension", b.BaseOperator)
	}

	// The channels are the second dimension; an input with one dimension is a batch of
	// one channel.
	channels := 1
	if X.Rank() > 1 {
		channels = X.Shape()[1]
	}

	for i, name := range []string{"scale", "B", "mean", "var"} {
		input := inputs[i+1]

		if !input.Shape().Equal(tensor.Shape{channels}) {
			reason := fmt.Sprintf("%s must have shape [%d], got %v", name, channels, input.Shape())

			return nil, ops.ErrInvalidInput(reason, b.BaseOperator)
		}

		if input.DataType() != X.DataType() {
			return nil, ops.ErrDataTypeMismatch(X.DataType(), input.DataType())
		}
	}

	var out *tensor.Tensor

	switch X.DataType() {
	case tensor.Float32:
		out = batchNormalize[float32](X, inputs[1:], channels, float64(b.epsilon))
	case tensor.Float64:
		out = batchNormalize[float64](X, inputs[1:], channels, float64(b.epsilon))
	default:
		return nil, ops.ErrInvalidInputType(0, X.DataType().String(), b.BaseOperator)
	}

	return []*tensor.Tensor{out}, nil
}

// batchNormalize computes scale * (X - mean) / sqrt(var + epsilon) + B per channel. The
// statistics hold, in order, the scale, B, mean and variance of every channel.
func batchNormalize[T ops.FloatType](X *tensor.Tensor, statistics []*tensor.Tensor, channels int, epsilon float64) *tensor.Tensor {
	scale := tensor.Data[T](statistics[0])
	bias := tensor.Data[T](statistics[1])
	mean := tensor.Data[T](statistics[2])
	variance := tensor.Data[T](statistics[3])

	// Per channel the normalization is the linear function factor*x + offset.
	factors := make([]T, channels)
	offsets := make([]T, channels)

	for c := range channels {
		factors[c] = T(float64(scale[c]) / math.Sqrt(float64(variance[c])+epsilon))
		offsets[c] = bias[c] - factors[c]*mean[c]
	}

	in := tensor.Data[T](X)
	out := make([]T, len(in))

	// The number of elements of one channel of one item of the batch.
	channelSize := 1
	if X.Rank() > 1 {
		channelSize = X.Shape()[2:].Size()
	}

	if channelSize > 0 {
		for start := 0; start < len(in); start += channelSize {
			c := (start / channelSize) % channels
			factor, offset := factors[c], offsets[c]

			for i := start; i < start+channelSize; i++ {
				out[i] = factor*in[i] + offset
			}
		}
	}

	return tensor.New(out, X.Shape()...)
}
