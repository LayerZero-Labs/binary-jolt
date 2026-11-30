typedef unsigned long long U;
static U word(const volatile unsigned char *p) {
 U v=0; for(unsigned i=0;i<8;i++) v|=((U)p[i])<<(8*i); return v;
}
U guest_main(const volatile unsigned char *p) {
 U n=word(p),x=word(p+8); volatile U a[16];
 for(U i=0;i<16;i++) a[i]=x^(i<<7)^(i<<19);
 for(U i=0;i<n;i++) { U j=(x^i)&15,old=a[j]; x=(x+old)^(i<<9); a[j]=(old<<1)^(x>>3)^i; }
 for(unsigned j=0;j<16;j++) x^=a[j]; return x;
}
