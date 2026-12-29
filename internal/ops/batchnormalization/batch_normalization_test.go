package batchnormalization

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

func attrsFixture(attrs ...*onnx.AttributeProto) *onnx.NodeProto {
	return &onnx.NodeProto{Attribute: attrs}
}

func TestBatchNormalizationInit(t *testing.T) {
	b, ok := batchNormalizationVersions[15]().(*BatchNormalization)
	assert.True(t, ok)

	assert.Nil(t, b.Init(ops.EmptyNodeProto()))
	assert.InDelta(t, 1e-5, b.epsilon, 1e-9)

	err := b.Init(attrsFixture(
		&onnx.AttributeProto{Name: "epsilon", F: 0.01},
		&onnx.AttributeProto{Name: "momentum", F: 0.5},
		&onnx.AttributeProto{Name: "training_mode", I: 0},
	))
	assert.Nil(t, err)
	assert.InDelta(t, 0.01, b.epsilon, 1e-9)
}

func TestBatchNormalizationInitErrors(t *testing.T) {
	trainingMode := attrsFixture(&onnx.AttributeProto{Name: "training_mode", I: 1})
	spatial := func(value int64) *onnx.NodeProto {
		return attrsFixture(&onnx.AttributeProto{Name: "spatial", I: value})
	}

	// Training is not supported.
	op := batchNormalizationVersions[14]()
	assert.Equal(t, ops.ErrUnsupportedAttribute("training_mode", op), op.Init(trainingMode))

	// 'training_mode' does not exist before opset 14, 'spatial' not after opset 8.
	op = batchNormalizationVersions[9]()
	assert.Equal(t, ops.ErrInvalidAttribute("training_mode", op), op.Init(trainingMode))
	assert.Equal(t, ops.ErrInvalidAttribute("spatial", op), op.Init(spatial(1)))

	// Only spatial statistics are supported.
	op = batchNormalizationVersions[7]()
	assert.Nil(t, op.Init(spatial(1)))
	assert.Equal(t, ops.ErrUnsupportedAttribute("spatial", op), op.Init(spatial(0)))

	err := op.Init(attrsFixture(&onnx.AttributeProto{Name: "unknown"}))
	assert.Equal(t, ops.ErrInvalidAttribute("unknown", op), err)
}

func TestBatchNormalization(t *testing.T) {
	// Without epsilon channel 0 computes 2*(x-1)/2 + 10 = x + 9, and channel 1 computes
	// 3*(x-2)/3 - 1 = x - 3.
	statistics := []*tensor.Tensor{
		tensor.New([]float32{2, 3}, 2),
		tensor.New([]float32{10, -1}, 2),
		tensor.New([]float32{1, 2}, 2),
		tensor.New([]float32{4, 9}, 2),
	}

	tests := []struct {
		version  int64
		shape    []int
		data     []float32
		expected []float32
	}{
		// Shape [batch, channels].
		{7, []int{2, 2}, []float32{1, 2, 3, 4}, []float32{10, -1, 12, 1}},
		// Shape [batch, channels, length].
		{9, []int{1, 2, 3}, []float32{1, 2, 3, 4, 5, 6}, []float32{10, 11, 12, 1, 2, 3}},
		// Shape [batch, channels, height, width].
		{
			14,
			[]int{2, 2, 1, 2},
			[]float32{1, 2, 3, 4, 5, 6, 7, 8},
			[]float32{10, 11, 0, 1, 14, 15, 4, 5},
		},
		{15, []int{1, 2, 3}, []float32{1, 2, 3, 4, 5, 6}, []float32{10, 11, 12, 1, 2, 3}},
		// An empty batch.
		{15, []int{0, 2, 3}, []float32{}, []float32{}},
	}

	for _, test := range tests {
		op := batchNormalizationVersions[test.version]()
		assert.Nil(t, op.Init(attrsFixture(&onnx.AttributeProto{Name: "epsilon", F: 0})))

		inputs := append([]*tensor.Tensor{tensor.New(test.data, test.shape...)}, statistics...)

		inputs, err := op.ValidateInputs(inputs)
		assert.Nil(t, err)

		res, err := op.Apply(inputs)
		assert.Nil(t, err)

		if err == nil {
			assert.Equal(t, tensor.Shape(test.shape), res[0].Shape())
			assert.InDeltaSlice(t, test.expected, res[0].Data(), 1e-5)
		}
	}
}

func TestBatchNormalizationEpsilon(t *testing.T) {
	// With a variance of 3 and an epsilon of 1 the input is divided by 2.
	op := batchNormalizationVersions[15]()
	assert.Nil(t, op.Init(attrsFixture(&onnx.AttributeProto{Name: "epsilon", F: 1})))

	res, err := op.Apply([]*tensor.Tensor{
		tensor.New([]float64{2, 4, 6}, 3, 1),
		tensor.New([]float64{1}, 1),
		tensor.New([]float64{0}, 1),
		tensor.New([]float64{0}, 1),
		tensor.New([]float64{3}, 1),
	})
	assert.Nil(t, err)
	assert.InDeltaSlice(t, []float64{1, 2, 3}, res[0].Data(), 1e-12)
}

func TestBatchNormalizationOneDimension(t *testing.T) {
	// An input with one dimension has a single channel.
	op := batchNormalizationVersions[15]()
	assert.Nil(t, op.Init(attrsFixture(&onnx.AttributeProto{Name: "epsilon", F: 0})))

	res, err := op.Apply([]*tensor.Tensor{
		tensor.New([]float32{1, 2, 3}, 3),
		tensor.New([]float32{2}, 1),
		tensor.New([]float32{1}, 1),
		tensor.New([]float32{1}, 1),
		tensor.New([]float32{1}, 1),
	})
	assert.Nil(t, err)
	assert.InDeltaSlice(t, []float32{1, 3, 5}, res[0].Data(), 1e-5)
}

func TestBatchNormalizationInvalidInputs(t *testing.T) {
	op := batchNormalizationVersions[15]()
	assert.Nil(t, op.Init(ops.EmptyNodeProto()))

	X := ops.Float32TensorFixture(1, 2, 3)
	two := tensor.New([]float32{1, 1}, 2)

	// The statistics must have one value per channel.
	_, err := op.Apply([]*tensor.Tensor{X, two, two, tensor.New([]float32{1, 1, 1}, 3), two})
	assert.NotNil(t, err)

	// And the data type of X.
	_, err = op.Apply([]*tensor.Tensor{X, two, two, two, tensor.New([]float64{1, 1}, 2)})
	assert.Equal(t, ops.ErrDataTypeMismatch(tensor.Float32, tensor.Float64), err)

	// A scalar has no batch dimension.
	_, err = op.Apply([]*tensor.Tensor{tensor.Scalar(float32(1)), two, two, two, two})
	assert.NotNil(t, err)
}

func TestInputValidationBatchNormalization(t *testing.T) {
	op := batchNormalizationVersions[15]()
	two := tensor.New([]float32{1, 1}, 2)

	inputs := []*tensor.Tensor{ops.Float32TensorFixture(1, 2, 3), two, two, two, two}

	validated, err := op.ValidateInputs(inputs)
	assert.Nil(t, err)
	assert.Equal(t, inputs, validated)

	_, err = op.ValidateInputs(inputs[:4])
	assert.Equal(t, ops.ErrInvalidInputCount(4, batchNormalization15BaseOpFixture()), err)

	ints := []*tensor.Tensor{tensor.New([]int64{1, 2}, 1, 2), two, two, two, two}
	_, err = op.ValidateInputs(ints)
	assert.Equal(t, ops.ErrInvalidInputType(0, "int64", batchNormalization15BaseOpFixture()), err)
}

func batchNormalization15BaseOpFixture() ops.BaseOperator {
	return ops.NewBaseOperator(15, 5, 5, batchNormalizationTypeConstraints, "batchnormalization")
}
