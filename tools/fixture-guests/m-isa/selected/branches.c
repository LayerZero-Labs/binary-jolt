typedef unsigned long long U;
static U word(const volatile unsigned char *p) {
 U v=0; for(unsigned i=0;i<8;i++) v|=((U)p[i])<<(8*i); return v;
}
U guest_main(const volatile unsigned char *p) {
 U n=word(p),x=word(p+8); for(U i=0;i<n;i++) { if((x^(i<<1))&1) x=(x<<3)+i+17; else x=(x>>1)^(i<<11)^0xd1b5ULL; x^=x<<5; } return x;
}
