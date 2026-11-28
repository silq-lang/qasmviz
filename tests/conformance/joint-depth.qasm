include "stdgates.inc";
qubit[4] q;
bit a;
bit b;
h q[0];
h q[1];
a = measure q[0];
b = measure q[1];
if (a) { t q[2]; }
if (b) { t q[3]; }
