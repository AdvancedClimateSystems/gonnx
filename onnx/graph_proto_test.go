package onnx

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/advancedclimatesystems/gonnx/v2/tensor"
)

func TestTensorFromProtoRawUint64(t *testing.T) {
	expected := []uint64{1, 1 << 32, math.MaxUint64}

	var rawData []byte
	for _, value := range expected {
		rawData = binary.LittleEndian.AppendUint64(rawData, value)
	}

	result, err := TensorFromProto(&TensorProto{
		DataType: int32(TensorProto_UINT64),
		Dims:     []int64{3},
		RawData:  rawData,
	})

	assert.NoError(t, err)
	assert.Equal(t, expected, tensor.Data[uint64](result))
}
