package castlike

import (
	"reflect"
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

func TestCastLikeInit(t *testing.T) {
	c := castLikeVersions[15]()
	assert.Nil(t, c.Init(ops.EmptyNodeProto()))

	err := c.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "to"}}})
	assert.Equal(t, ops.ErrInvalidAttribute("to", c), err)
}

func TestCastLike(t *testing.T) {
	tests := []struct {
		backing  any
		target   any
		expected any
	}{
		{[]float32{1.9, -2.2, 3}, []int64{0}, []int64{1, -2, 3}},
		{[]float32{1.5, 2.5}, []float64{0}, []float64{1.5, 2.5}},
		{[]float64{1.5, 2.5}, []float32{0}, []float32{1.5, 2.5}},
		{[]int64{1, 2, 3}, []float32{0}, []float32{1, 2, 3}},
		{[]int32{1, 2, 3}, []uint16{0}, []uint16{1, 2, 3}},
		{[]int64{0, 2, -1}, []bool{false}, []bool{false, true, true}},
		{[]bool{true, false}, []int32{0}, []int32{1, 0}},
		// Casting to the type the input already has.
		{[]float32{1, 2}, []float32{0}, []float32{1, 2}},
	}

	for _, test := range tests {
		castLike := castLikeVersions[15]()
		assert.Nil(t, castLike.Init(ops.EmptyNodeProto()))

		in := ops.TensorWithBackingFixture(test.backing, 1, reflect.ValueOf(test.backing).Len())
		// Only the data type of the target is used, not its shape or values.
		target := ops.TensorWithBackingFixture(test.target, 1)

		inputs, err := castLike.ValidateInputs([]*tensor.Tensor{in, target})
		assert.Nil(t, err)

		res, err := castLike.Apply(inputs)
		assert.Nil(t, err)

		if err == nil {
			assert.Equal(t, test.expected, res[0].Data())
			assert.Equal(t, in.Shape(), res[0].Shape())
			assert.Equal(t, target.DataType(), res[0].DataType())
		}
	}
}

func TestInputValidationCastLike(t *testing.T) {
	tests := []struct {
		inputs []*tensor.Tensor
		err    error
	}{
		{
			[]*tensor.Tensor{
				ops.TensorWithBackingFixture([]float32{1, 2}, 2),
				ops.TensorWithBackingFixture([]int64{1}, 1),
			},
			nil,
		},
		{
			[]*tensor.Tensor{ops.TensorWithBackingFixture([]float32{1, 2}, 2)},
			ops.ErrInvalidInputCount(1, castLike15BaseOpFixture()),
		},
		{
			[]*tensor.Tensor{
				ops.TensorWithBackingFixture([]int8{1, 2}, 2),
				ops.TensorWithBackingFixture([]int64{1}, 1),
			},
			ops.ErrInvalidInputType(0, "int8", castLike15BaseOpFixture()),
		},
		{
			[]*tensor.Tensor{
				ops.TensorWithBackingFixture([]float32{1, 2}, 2),
				ops.TensorWithBackingFixture([]uint8{1}, 1),
			},
			ops.ErrInvalidInputType(1, "uint8", castLike15BaseOpFixture()),
		},
	}

	for _, test := range tests {
		castLike := castLikeVersions[15]()
		validated, err := castLike.ValidateInputs(test.inputs)

		assert.Equal(t, test.err, err)

		if test.err == nil {
			assert.Equal(t, test.inputs, validated)
		}
	}
}

func castLike15BaseOpFixture() ops.BaseOperator {
	return ops.NewBaseOperator(15, 2, 2, castLikeTypeConstraints, "castlike")
}

func TestCastLikeSaturate(t *testing.T) {
	saturate := &onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "saturate", I: 0}}}

	castLike := castLikeVersions[19]()
	assert.Nil(t, castLike.Init(ops.EmptyNodeProto()))
	assert.Nil(t, castLike.Init(saturate))

	res, err := castLike.Apply([]*tensor.Tensor{
		ops.TensorWithBackingFixture([]float32{1.5, -2.5, 3}, 3),
		ops.TensorWithBackingFixture([]int64{0}, 1),
	})
	assert.Nil(t, err)
	assert.Equal(t, []int64{1, -2, 3}, res[0].Data())

	// 'saturate' does not exist before opset 19.
	old := castLikeVersions[15]()
	assert.Equal(t, ops.ErrInvalidAttribute("saturate", old), old.Init(saturate))
}
