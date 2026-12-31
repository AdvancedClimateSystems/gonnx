package reducemean

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var reduceMeanTypeConstraints = [][]tensor.DataType{
	{tensor.Uint32, tensor.Uint64, tensor.Int32, tensor.Int64, tensor.Float32, tensor.Float64},
}

// Since opset 18 the axes are an optional input.
var reduceMean18TypeConstraints = [][]tensor.DataType{
	{tensor.Uint32, tensor.Uint64, tensor.Int32, tensor.Int64, tensor.Float32, tensor.Float64},
	{tensor.Int64},
}

// ReduceMean represents the ONNX reduceMean operator.
type ReduceMean struct {
	ops.BaseOperator

	attributes ops.ReduceAttributes
}

// newReduceMean creates a new reduceMean operator.
func newReduceMean(version int, typeConstraints [][]tensor.DataType) ops.Operator {
	return &ReduceMean{
		BaseOperator: ops.NewBaseOperator(
			version,
			1,
			ops.ReduceMaxInputs(version),
			typeConstraints,
			"reducemean",
		),
		attributes: ops.NewReduceAttributes(),
	}
}

// Init initializes the reduceMean operator.
func (r *ReduceMean) Init(n *onnx.NodeProto) error {
	return r.attributes.Parse(n, r)
}

// Apply applies the reduceMean operator.
func (r *ReduceMean) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	return r.attributes.Apply(inputs, ops.ReduceMean)
}
