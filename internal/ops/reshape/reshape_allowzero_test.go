package reshape

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

func allowZeroFixture(value int64) *onnx.NodeProto {
	return &onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "allowzero", I: value}}}
}

func TestReshapeAllowZeroInit(t *testing.T) {
	for _, version := range []int64{14, 19} {
		reshape, ok := reshapeVersions[version]().(*Reshape)
		assert.True(t, ok)

		assert.Nil(t, reshape.Init(ops.EmptyNodeProto()))
		assert.False(t, reshape.allowZero)

		assert.Nil(t, reshape.Init(allowZeroFixture(1)))
		assert.True(t, reshape.allowZero)

		assert.Nil(t, reshape.Init(allowZeroFixture(0)))
		assert.False(t, reshape.allowZero)

		err := reshape.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "unknown"}}})
		assert.Equal(t, ops.ErrInvalidAttribute("unknown", reshape), err)
	}

	// The attribute does not exist before opset 14.
	old := reshapeVersions[13]()
	assert.Equal(t, ops.ErrInvalidAttribute("allowzero", old), old.Init(allowZeroFixture(1)))
}

func TestReshapeAllowZero(t *testing.T) {
	tests := []struct {
		version    int64
		attrs      *onnx.NodeProto
		inputShape []int
		newShape   []int64
		expected   tensor.Shape
	}{
		// By default a 0 copies the size of the dimension of the input.
		{14, ops.EmptyNodeProto(), []int{2, 3, 4}, []int64{0, 12}, tensor.Shape{2, 12}},
		{14, allowZeroFixture(0), []int{2, 3, 4}, []int64{0, -1}, tensor.Shape{2, 12}},
		{19, allowZeroFixture(0), []int{2, 3, 4}, []int64{0, 0, 4}, tensor.Shape{2, 3, 4}},
		// With allowzero a 0 is an empty dimension.
		{14, allowZeroFixture(1), []int{0, 3, 4}, []int64{3, 4, 0}, tensor.Shape{3, 4, 0}},
		{19, allowZeroFixture(1), []int{0, 3, 4}, []int64{0, 7}, tensor.Shape{0, 7}},
		// Without a 0 in the shape allowzero changes nothing.
		{14, allowZeroFixture(1), []int{2, 3, 4}, []int64{4, -1}, tensor.Shape{4, 6}},
	}

	for _, test := range tests {
		reshape := reshapeVersions[test.version]()
		assert.Nil(t, reshape.Init(test.attrs))

		size := tensor.Shape(test.inputShape).Size()
		inputs := []*tensor.Tensor{
			tensor.New(make([]float32, size), test.inputShape...),
			tensor.New(test.newShape, len(test.newShape)),
		}

		res, err := reshape.Apply(inputs)
		assert.Nil(t, err)

		if err == nil {
			assert.Equal(t, test.expected, res[0].Shape())
		}
	}
}

func TestReshapeAllowZeroErrors(t *testing.T) {
	reshape := reshapeVersions[14]()
	assert.Nil(t, reshape.Init(allowZeroFixture(1)))

	// A 0 and a -1 cannot be combined, as the -1 dimension can not be determined.
	_, err := reshape.Apply([]*tensor.Tensor{
		tensor.New([]float32{}, 0, 3),
		tensor.New([]int64{0, -1}, 2),
	})
	assert.NotNil(t, err)

	// A 0 is an empty dimension, which does not fit a tensor with elements.
	_, err = reshape.Apply([]*tensor.Tensor{
		ops.Float32TensorFixture(2, 3),
		tensor.New([]int64{0, 3}, 2),
	})
	assert.NotNil(t, err)
}
