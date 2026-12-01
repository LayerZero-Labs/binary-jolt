typedef unsigned long long U;
static U word(const volatile unsigned char *p) {
 U v=0; for(unsigned i=0;i<8;i++) v|=((U)p[i])<<(8*i); return v;
}
U guest_main(const volatile unsigned char *p) {
 U n=word(p),x=word(p+8); for(U i=0;i<n;i++) { x+=i^0x9e37ULL; x^=x<<7; x^=x>>9; } return x;
}
