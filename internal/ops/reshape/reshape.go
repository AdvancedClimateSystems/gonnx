package reshape

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var reshapeTypeConstraints = [][]tensor.DataType{ops.AllTypes, {tensor.Int64}}

const (
	ReshapeMinInputs = 2
	ReshapeMaxInputs = 2

	// allowZeroVersion is the operator version that introduced the allowzero attribute.
	allowZeroVersion = 14
)

// Reshape represents the ONNX reshape operator.
type Reshape struct {
	ops.BaseOperator

	allowZero bool
}

// newReshape creates a new reshape operator.
func newReshape(version int, typeConstraints [][]tensor.DataType) ops.Operator {
	return &Reshape{
		BaseOperator: ops.NewBaseOperator(
			version,
			ReshapeMinInputs,
			ReshapeMaxInputs,
			typeConstraints,
			"reshape",
		),
	}
}

// Init initializes the reshape operator.
func (r *Reshape) Init(n *onnx.NodeProto) error {
	if r.Version() < allowZeroVersion {
		return nil
	}

	for _, attr := range n.GetAttribute() {
		if attr.GetName() != "allowzero" {
			return ops.ErrInvalidAttribute(attr.GetName(), r)
		}

		r.allowZero = ops.Int64ToBool(attr.GetI())
	}

	return nil
}

// Apply applies the reshape operator.
func (r *Reshape) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	t := inputs[0]

	newShape, err := ops.AnyToIntSlice(inputs[1].Data())
	if err != nil {
		return nil, err
	}

	err = processShape(newShape, t.Shape(), r.allowZero)
	if err != nil {
		return nil, err
	}

	out, err := t.Reshape(newShape...)
	if err != nil {
		return nil, err
	}

	return []*tensor.Tensor{out}, nil
}

// processShape replaces the special values in newShape: -1 is inferred from the remaining
// dimensions, and 0 is copied from currentShape unless allowZero makes it an empty dimension.
func processShape(newShape, currentShape []int, allowZero bool) error {
	for i := 0; i < len(newShape); i++ {
		if newShape[i] == 0 && !allowZero {
			if i >= len(currentShape) {
				return ops.ErrDimension("could not infer dim size")
			}

			newShape[i] = currentShape[i]
		}
	}

	// Calculate the total number of elements in the original tensor.
	totalSize := ops.NElements(currentShape...)

	for i := 0; i < len(newShape); i++ {
		// When encountering a -1 dim size, calculate which size this should be.
		if newShape[i] == -1 {
			remainingSize := totalSize

			for j := 0; j < len(newShape); j++ {
				if j == i {
					continue
				}

				if newShape[j] == -1 {
					return ops.ErrDimension("at most one -1 dim size is allowed")
				}

				if newShape[j] == 0 {
					return ops.ErrDimension("cannot infer the -1 dim size next to an empty dimension")
				}

				remainingSize /= newShape[j]
			}

			newShape[i] = remainingSize

			break
		}
	}

	return nil
}
