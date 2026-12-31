//
// RT64
//

struct FbChangesDrawCommonCB {
    uint2 Resolution;
    uint SmoothFilter;
};

[[vk::push_constant]] ConstantBuffer<FbChangesDrawCommonCB> gConstants : register(b0);
Texture2D<float4> gColor : register(t1);
Texture2D<uint> gBoolean : register(t3);

float4 PSMain(in float4 pos : SV_Position, in float2 uv : TEXCOORD0) : SV_TARGET {
    int2 res = int2(gConstants.Resolution);
    int2 maxCoord = res - 1;
    int2 nearestCoord = clamp(int2(uv * float2(res)), int2(0, 0), maxCoord);
    uint pixelChanged = gBoolean.Load(int3(nearestCoord, 0));
    if (pixelChanged == 0) {
        discard;
    }

    float4 baseCol = gColor.Load(int3(nearestCoord, 0));
    if (gConstants.SmoothFilter == 0) {
        return baseCol;
    }

    float2 texelPos = uv * float2(res) - 0.5f;
    int2 p0 = int2(floor(texelPos));
    float2 f = frac(texelPos);
    int2 c00 = clamp(p0, int2(0, 0), maxCoord);
    int2 c10 = clamp(p0 + int2(1, 0), int2(0, 0), maxCoord);
    int2 c01 = clamp(p0 + int2(0, 1), int2(0, 0), maxCoord);
    int2 c11 = clamp(p0 + int2(1, 1), int2(0, 0), maxCoord);

    float4 s00 = (gBoolean.Load(int3(c00, 0)) != 0) ? gColor.Load(int3(c00, 0)) : baseCol;
    float4 s10 = (gBoolean.Load(int3(c10, 0)) != 0) ? gColor.Load(int3(c10, 0)) : baseCol;
    float4 s01 = (gBoolean.Load(int3(c01, 0)) != 0) ? gColor.Load(int3(c01, 0)) : baseCol;
    float4 s11 = (gBoolean.Load(int3(c11, 0)) != 0) ? gColor.Load(int3(c11, 0)) : baseCol;
    return lerp(lerp(s00, s10, f.x), lerp(s01, s11, f.x), f.y);
}