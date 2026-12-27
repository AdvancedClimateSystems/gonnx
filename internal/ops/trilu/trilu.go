package trilu

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

var triluTypeConstraints = [][]tensor.DataType{ops.AllTypes, {tensor.Int64}}

const (
	MinTriluInputs = 1
	MaxTriluInputs = 2

	// minRank is the lowest rank of a tensor that contains matrices.
	minRank = 2
)

// Trilu represents the ONNX trilu operator.
type Trilu struct {
	ops.BaseOperator

	upper bool
}

// newTrilu creates a new trilu operator.
func newTrilu(version int, typeConstraints [][]tensor.DataType) ops.Operator {
	return &Trilu{
		BaseOperator: ops.NewBaseOperator(
			version,
			MinTriluInputs,
			MaxTriluInputs,
			typeConstraints,
			"trilu",
		),
		upper: true,
	}
}

// Init initializes the trilu operator.
func (t *Trilu) Init(n *onnx.NodeProto) error {
	for _, attr := range n.GetAttribute() {
		switch attr.GetName() {
		case "upper":
			t.upper = ops.Int64ToBool(attr.GetI())
		default:
			return ops.ErrInvalidAttribute(attr.GetName(), t)
		}
	}

	return nil
}

// Apply applies the trilu operator.
func (t *Trilu) Apply(inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
	if inputs[0].Rank() < minRank {
		return nil, ops.ErrInvalidInput("input tensor must be at least rank 2", t.BaseOperator)
	}

	diagonal := 0

	if inputs[1] != nil {
		k := tensor.Data[int64](inputs[1])
		if len(k) != 1 {
			return nil, ops.ErrInvalidInput("k must be a scalar or a tensor with one element", t.BaseOperator)
		}

		diagonal = int(k[0])
	}

	out := inputs[0].Clone()

	switch data := out.Data().(type) {
	case []float32:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	case []float64:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	case []int8:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	case []int16:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	case []int32:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	case []int64:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	case []uint8:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	case []uint16:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	case []uint32:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	case []uint64:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	case []bool:
		zeroTriangle(data, out.Shape(), diagonal, t.upper)
	default:
		return nil, ops.ErrInvalidType(out.DataType())
	}

	return []*tensor.Tensor{out}, nil
}

// zeroTriangle clears the elements below (upper) or above (lower) the given diagonal of
// every matrix in data.
func zeroTriangle[T tensor.Element](data []T, shape tensor.Shape, diagonal int, upper bool) {
	rows, columns := shape[len(shape)-2], shape[len(shape)-1]
	if columns == 0 {
		return
	}

	for i := 0; i < len(data)/columns; i++ {
		row := data[i*columns:][:columns]
		column := i%rows + diagonal

		if upper {
			clear(row[:min(max(column, 0), columns)])
		} else {
			clear(row[min(max(column+1, 0), columns):])
		}
	}
}
