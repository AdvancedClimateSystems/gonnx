package reducemin

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var reduceMinTypeConstraints = [][]tensor.DataType{
	{tensor.Uint8, tensor.Int8, tensor.Uint32, tensor.Uint64, tensor.Int32, tensor.Int64, tensor.Float32, tensor.Float64},
}

// Since opset 18 the axes are an optional input.
var reduceMin18TypeConstraints = [][]tensor.DataType{
	{tensor.Uint8, tensor.Int8, tensor.Uint32, tensor.Uint64, tensor.Int32, tensor.Int64, tensor.Float32, tensor.Float64},
	{tensor.Int64},
}

// Since opset 20 booleans are supported.
var reduceMin20TypeConstraints = [][]tensor.DataType{
	{tensor.Bool, tensor.Uint8, tensor.Int8, tensor.Uint32, tensor.Uint64, tensor.Int32, tensor.Int64, tensor.Float32, tensor.Float64},
	{tensor.Int64},
}

var reduceMin11TypeConstraints = [][]tensor.DataType{
	{tensor.Uint32, tensor.Uint64, tensor.Int32, tensor.Int64, tensor.Float32, tensor.Float64},
}

const (
	MinReduceMinAttributes = 1
	MaxReduceMinAttributes = 2
)

// ReduceMin represents the ONNX reduceMin operator.
type ReduceMin struct {
	ops.BaseOperator

	attributes ops.ReduceAttributes
}

// newReduceMin creates a new reduceMin operator.
func newReduceMin(version int, typeConstraints [][]tensor.DataType) ops.Operator {
	return &ReduceMin{
		BaseOperator: ops.NewBaseOperator(
			version,
			1,
			ops.ReduceMaxInputs(version),
			typeConstraints,
			"reducemin",
		),
		attributes: ops.NewReduceAttributes(),
	}
}

// Init initializes the reduceMin operator.
func (r *ReduceMin) Init(n *onnx.NodeProto) error {
	attributes := n.GetAttribute()
	if r.Version() < ops.ReduceAxesInputVersion && (len(attributes) == 0 || len(attributes) > MaxReduceMinAttributes) {
		return ops.ErrInvalidOptionalAttributeCount(MinReduceMinAttributes, MaxReduceMinAttributes, len(attributes), r)
	}

	return r.attributes.Parse(n, r)
}

// Apply applies the reduceMin operator.
func (r *ReduceMin) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	return r.attributes.Apply(inputs, ops.ReduceMin)
}
