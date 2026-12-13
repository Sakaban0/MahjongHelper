// Fixed-size BGR kernels. No Python, OpenCV, or CRT dependencies.
using Byte = unsigned char;
#define API extern "C" __declspec(dllexport)
extern "C" { int _fltused = 0; }

static inline int larger(int a, int b) { return a > b ? a : b; }
static inline int smaller(int a, int b) { return a < b ? a : b; }

static inline void pigment(const Byte* src, float* dst, int count) {
    for (int i=0; i<count; ++i, src+=3, dst+=3) {
        int b=src[0], g=src[1], r=src[2];
        int range=larger(larger(b,g),r)-smaller(smaller(b,g),r);
        bool amber=(r>235 && g>180 && b<146);
        bool lime=(g>207 && r<115 && b>107 && b<163);
        bool keep=range>32 && !amber && !lime;
        dst[0]=keep ? larger(0,250-b) : 0;
        dst[1]=keep ? larger(0,250-g) : 0;
        dst[2]=keep ? larger(0,250-r) : 0;
    }
}

static inline bool blue(const Byte* p) {
    return p[0]>p[2]+42 && p[0]>p[1]+40;
}

static bool white(const Byte* face) {
    int corners[4]={};
    bool horizontal=false;
    for (int edge=0; edge<2; ++edge) {
        for (int y=edge*36; y<edge*36+14; ++y) {
            const Byte* row=face+120*y;
            int hits=0;
            for (int x=8; x<32; ++x) hits+=blue(row+3*x);
            horizontal |= hits>=6;
            if (y>=2+35*edge && y<13+35*edge) {
                for (int x=2; x<12; ++x) {
                    corners[edge]+=blue(row+3*x);
                    corners[edge+2]+=blue(row+3*(x+26));
                }
            }
        }
    }
    if (!horizontal) return false;
    int count=0;
    for (int n : corners) count+=n>=3;
    if (count<3 && smaller(corners[0],corners[2])<8 &&
                   smaller(corners[1],corners[3])<8) return false;

    int coloured=0, blueCount=0, dark=0, maxDark=0, minLight=256;
    for (int y=12; y<38; ++y) {
        for (int x=10; x<30; ++x) {
            const Byte* p=face+120*y+3*x;
            if (blue(p) && ++blueCount>=8) return false; // 1.5% of 520
            if (y==12 || y==37) continue;
            int b=p[0],g=p[1],r=p[2];
            if (larger(larger(b,g),r)-smaller(smaller(b,g),r)>35 &&
                ++coloured>=17) return false; // 3.5% of 480
            for (int k=0;k<3;++k) {
                if (p[k]<=175) { ++dark; maxDark=larger(maxDark,p[k]); }
                else minLight=smaller(minLight,p[k]);
            }
        }
    }
    // The median of 1440 channels averages the two middle samples.
    return dark<720 || (dark==720 && maxDark+minLight>350);
}

API void jade_ink_v1(const Byte* src, float* dst, int count) {
    pigment(src,dst,count);
}

API void jade_faces_v1(const Byte* src, Byte* flags, float* dst, int count) {
    for (int i=0;i<count;++i,src+=6000) {
        flags[i]=white(src);
        if (dst) {
            for (int y=5;y<45;++y,dst+=96)
                pigment(src+120*y+12,dst,32);
        }
    }
}
