OPENQASM 2.0;
include "qelib1.inc";
gate gate_PauliEvolution(param0) q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11 { sdg q2; h q2; sdg q3; h q3; h q8; sdg q9; h q9; cx q9,q8; cx q8,q3; cx q3,q2; rz(-0.2165001437306118) q2; cx q3,q2; h q2; s q2; cx q8,q3; h q3; s q3; cx q9,q8; h q8; h q9; s q9; }
gate gate_PauliEvolution_127085026048816(param0) q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11 { sdg q2; h q2; sdg q5; h q5; h q6; sdg q9; h q9; cx q9,q6; cx q6,q5; cx q5,q2; rz(-0.07717352923891363) q2; cx q5,q2; h q2; s q2; cx q6,q5; h q5; s q5; cx q9,q6; h q6; h q9; s q9; }
gate gate_PauliEvolution_127085026036816(param0) q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11 { sdg q0; h q0; sdg q3; h q3; sdg q8; h q8; h q11; cx q11,q8; cx q8,q3; cx q3,q0; rz(0.07716344356767635) q0; cx q3,q0; h q0; s q0; cx q8,q3; h q3; s q3; cx q11,q8; h q8; s q8; h q11; }
gate gate_EvolvedOps(param0,param1,param2) q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11 { gate_PauliEvolution(-0.8660005749224472) q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11; gate_PauliEvolution_127085026048816(-0.3086941169556545) q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11; gate_PauliEvolution_127085026036816(-0.3086537742707054) q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11; }
qreg q[12];
x q[0];
x q[1];
x q[2];
x q[6];
x q[7];
x q[8];
gate_EvolvedOps(-0.8660005749224472,-0.3086941169556545,-0.3086537742707054) q[0],q[1],q[2],q[3],q[4],q[5],q[6],q[7],q[8],q[9],q[10],q[11];