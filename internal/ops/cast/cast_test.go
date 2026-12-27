package cast

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

func TestCastInit(t *testing.T) {
	c := &Cast{}

	err := c.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "to", I: 1}}})
	assert.Nil(t, err)
	assert.Equal(t, int32(1), c.to)
}

func TestCast(t *testing.T) {
	tests := []struct {
		version  int64
		backing  interface{}
		shape    []int
		to       int64
		expected interface{}
	}{
		{
			13,
			[]float32{1.0, 1.0},
			[]int{2},
			11,
			[]float64{1.0, 1.0},
		},
		{
			9,
			[]float32{1.3, 1.8},
			[]int{2},
			4,
			[]uint16{1, 1},
		},
		{
			6,
			[]int8{1, 1},
			[]int{2},
			1,
			[]float32{1.0, 1.0},
		},
		{
			13,
			[]int64{1, 1},
			[]int{2},
			11,
			[]float64{1.0, 1.0},
		},
		{
			13,
			[]float64{1.4, 1.5},
			[]int{2},
			3,
			[]int8{1, 1},
		},
		{
			13,
			[]float64{1.0, 0.0},
			[]int{2},
			9,
			[]bool{true, false},
		},
		{
			13,
			[]bool{false, true},
			[]int{2},
			1,
			[]float32{0.0, 1.0},
		},
	}

	for _, test := range tests {
		cast := castVersions[test.version]()
		_ = cast.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "to", I: test.to}}})
		inputs := []*tensor.Tensor{ops.TensorWithBackingFixture(test.backing, test.shape...)}

		res, err := cast.Apply(inputs)
		assert.Nil(t, err)

		assert.Nil(t, err)
		assert.Equal(t, test.expected, res[0].Data())
	}
}

func TestInputValidationCast(t *testing.T) {
	tests := []struct {
		version int64
		inputs  []*tensor.Tensor
		err     error
	}{
		{
			13,
			[]*tensor.Tensor{ops.TensorWithBackingFixture([]uint32{1, 2}, 2)},
			nil,
		},
		{
			13,
			[]*tensor.Tensor{ops.TensorWithBackingFixture([]float32{1, 2}, 2)},
			nil,
		},
		{
			13,
			[]*tensor.Tensor{
				ops.TensorWithBackingFixture([]float64{1, 2}, 2),
				ops.TensorWithBackingFixture([]float64{3, 4}, 2),
			},
			ops.ErrInvalidInputCount(2, cast13BaseOpFixture()),
		},
		{
			13,
			[]*tensor.Tensor{
				ops.TensorWithBackingFixture([]int8{1, 2}, 2)},
			ops.ErrInvalidInputType(0, "int8", cast13BaseOpFixture()),
		},
	}

	for _, test := range tests {
		cast := castVersions[test.version]()
		validated, err := cast.ValidateInputs(test.inputs)

		assert.Equal(t, test.err, err)

		if test.err == nil {
			assert.Equal(t, test.inputs, validated)
		}
	}
}

func cast13BaseOpFixture() ops.BaseOperator {
	return ops.NewBaseOperator(13, 1, 1, castTypeConstraints, "cast")
}
