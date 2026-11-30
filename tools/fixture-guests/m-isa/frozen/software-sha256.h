/* One ordinary SHA256 compression for each fixed 48-byte message. */
#include <stdint.h>
static uint32_t ror32(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }
static void sha256_48(const unsigned char message[48], unsigned char digest[32]) {
    uint32_t w[64];
    for (unsigned i = 0; i < 12; ++i)
        w[i] = ((uint32_t)message[4*i]<<24) | ((uint32_t)message[4*i+1]<<16) |
               ((uint32_t)message[4*i+2]<<8) | message[4*i+3];
    w[12]=0x80000000; w[13]=0; w[14]=0; w[15]=384;
    for (unsigned i = 16; i < 64; ++i) {
        uint32_t s0=ror32(w[i-15],7)^ror32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1=ror32(w[i-2],17)^ror32(w[i-2],19)^(w[i-2]>>10);
        w[i]=w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=0x6a09e667,b=0xbb67ae85,c=0x3c6ef372,d=0xa54ff53a;
    uint32_t e=0x510e527f,f=0x9b05688c,g=0x1f83d9ab,v=0x5be0cd19;
    /* Immediate round constants avoid a linked constant table in the selected
     * freestanding RV64I ROM. This is ordinary software SHA256, not an inline. */
#define SHA_ROUND(K,I) do { \
    uint32_t s1=ror32(e,6)^ror32(e,11)^ror32(e,25); \
    uint32_t t1=v+s1+((e&f)^((~e)&g))+(K)+w[(I)]; \
    uint32_t s0=ror32(a,2)^ror32(a,13)^ror32(a,22); \
    uint32_t t2=s0+((a&b)^(a&c)^(b&c)); \
    v=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2; \
} while (0)
    SHA_ROUND(0x428a2f98,0);
    SHA_ROUND(0x71374491,1);
    SHA_ROUND(0xb5c0fbcf,2);
    SHA_ROUND(0xe9b5dba5,3);
    SHA_ROUND(0x3956c25b,4);
    SHA_ROUND(0x59f111f1,5);
    SHA_ROUND(0x923f82a4,6);
    SHA_ROUND(0xab1c5ed5,7);
    SHA_ROUND(0xd807aa98,8);
    SHA_ROUND(0x12835b01,9);
    SHA_ROUND(0x243185be,10);
    SHA_ROUND(0x550c7dc3,11);
    SHA_ROUND(0x72be5d74,12);
    SHA_ROUND(0x80deb1fe,13);
    SHA_ROUND(0x9bdc06a7,14);
    SHA_ROUND(0xc19bf174,15);
    SHA_ROUND(0xe49b69c1,16);
    SHA_ROUND(0xefbe4786,17);
    SHA_ROUND(0x0fc19dc6,18);
    SHA_ROUND(0x240ca1cc,19);
    SHA_ROUND(0x2de92c6f,20);
    SHA_ROUND(0x4a7484aa,21);
    SHA_ROUND(0x5cb0a9dc,22);
    SHA_ROUND(0x76f988da,23);
    SHA_ROUND(0x983e5152,24);
    SHA_ROUND(0xa831c66d,25);
    SHA_ROUND(0xb00327c8,26);
    SHA_ROUND(0xbf597fc7,27);
    SHA_ROUND(0xc6e00bf3,28);
    SHA_ROUND(0xd5a79147,29);
    SHA_ROUND(0x06ca6351,30);
    SHA_ROUND(0x14292967,31);
    SHA_ROUND(0x27b70a85,32);
    SHA_ROUND(0x2e1b2138,33);
    SHA_ROUND(0x4d2c6dfc,34);
    SHA_ROUND(0x53380d13,35);
    SHA_ROUND(0x650a7354,36);
    SHA_ROUND(0x766a0abb,37);
    SHA_ROUND(0x81c2c92e,38);
    SHA_ROUND(0x92722c85,39);
    SHA_ROUND(0xa2bfe8a1,40);
    SHA_ROUND(0xa81a664b,41);
    SHA_ROUND(0xc24b8b70,42);
    SHA_ROUND(0xc76c51a3,43);
    SHA_ROUND(0xd192e819,44);
    SHA_ROUND(0xd6990624,45);
    SHA_ROUND(0xf40e3585,46);
    SHA_ROUND(0x106aa070,47);
    SHA_ROUND(0x19a4c116,48);
    SHA_ROUND(0x1e376c08,49);
    SHA_ROUND(0x2748774c,50);
    SHA_ROUND(0x34b0bcb5,51);
    SHA_ROUND(0x391c0cb3,52);
    SHA_ROUND(0x4ed8aa4a,53);
    SHA_ROUND(0x5b9cca4f,54);
    SHA_ROUND(0x682e6ff3,55);
    SHA_ROUND(0x748f82ee,56);
    SHA_ROUND(0x78a5636f,57);
    SHA_ROUND(0x84c87814,58);
    SHA_ROUND(0x8cc70208,59);
    SHA_ROUND(0x90befffa,60);
    SHA_ROUND(0xa4506ceb,61);
    SHA_ROUND(0xbef9a3f7,62);
    SHA_ROUND(0xc67178f2,63);
#undef SHA_ROUND
    uint32_t result[8]={a+0x6a09e667,b+0xbb67ae85,c+0x3c6ef372,d+0xa54ff53a,
                        e+0x510e527f,f+0x9b05688c,g+0x1f83d9ab,v+0x5be0cd19};
    for (unsigned i=0;i<8;++i) for (unsigned j=0;j<4;++j)
        digest[4*i+j]=(unsigned char)(result[i]>>(24-8*j));
}
static uint64_t software_sha256(uint64_t n,uint64_t seed) {
    unsigned char state[32]={0};
    for (uint64_t i=0;i<n;++i) {
        unsigned char message[48];
        for (unsigned j=0;j<8;++j) { message[j]=(unsigned char)(seed>>(8*j)); message[8+j]=(unsigned char)(i>>(8*j)); }
        for (unsigned j=0;j<32;++j) message[16+j]=state[j];
        sha256_48(message,state);
    }
    uint64_t out=0;
    for (unsigned j=0;j<8;++j) out|=(uint64_t)state[j]<<(8*j);
    return out;
}
