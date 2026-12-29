package reducemax

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var reduceMaxTypeConstraints = [][]tensor.DataType{
	{tensor.Uint8, tensor.Int8, tensor.Uint32, tensor.Uint64, tensor.Int32, tensor.Int64, tensor.Float32, tensor.Float64},
}

// Since opset 18 the axes are an optional input.
var reduceMax18TypeConstraints = [][]tensor.DataType{
	{tensor.Uint8, tensor.Int8, tensor.Uint32, tensor.Uint64, tensor.Int32, tensor.Int64, tensor.Float32, tensor.Float64},
	{tensor.Int64},
}

// Since opset 20 booleans are supported.
var reduceMax20TypeConstraints = [][]tensor.DataType{
	{tensor.Bool, tensor.Uint8, tensor.Int8, tensor.Uint32, tensor.Uint64, tensor.Int32, tensor.Int64, tensor.Float32, tensor.Float64},
	{tensor.Int64},
}

var reduceMax11TypeConstraints = [][]tensor.DataType{
	{tensor.Uint32, tensor.Uint64, tensor.Int32, tensor.Int64, tensor.Float32, tensor.Float64},
}

const (
	MinReduceMaxAttributes = 1
	MaxReduceMaxAttributes = 2
)

// ReduceMax represents the ONNX reduceMax operator.
type ReduceMax struct {
	ops.BaseOperator

	attributes ops.ReduceAttributes
}

// newReduceMax creates a new reduceMax operator.
func newReduceMax(version int, typeConstraints [][]tensor.DataType) ops.Operator {
	return &ReduceMax{
		BaseOperator: ops.NewBaseOperator(
			version,
			1,
			ops.ReduceMaxInputs(version),
			typeConstraints,
			"reducemax",
		),
		attributes: ops.NewReduceAttributes(),
	}
}

// Init initializes the reduceMax operator.
func (r *ReduceMax) Init(n *onnx.NodeProto) error {
	attributes := n.GetAttribute()
	if r.Version() < ops.ReduceAxesInputVersion && (len(attributes) == 0 || len(attributes) > MaxReduceMaxAttributes) {
		return ops.ErrInvalidOptionalAttributeCount(MinReduceMaxAttributes, MaxReduceMaxAttributes, len(attributes), r)
	}

	return r.attributes.Parse(n, r)
}

// Apply applies the reduceMax operator.
func (r *ReduceMax) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	return r.attributes.Apply(inputs, ops.ReduceMax)
}
