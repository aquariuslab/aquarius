; Print the first 14 Fibonacci numbers (0..233) mod 256 via TERM_OUT (0xF0).
  LDI R0, 14
  ST  R0, [0x0A]      ; count
  LDI R0, 0
  ST  R0, [0x08]      ; A = 0
  LDI R0, 1
  ST  R0, [0x09]      ; B = 1

fib_loop:
  LD  R0, [0x08]
  JAL print_dec
  LD  R0, [0x0A]
  ADDI R0, 255        ; count--
  ST  R0, [0x0A]
  BEQ fib_done
  LDI R0, ' '
  ST  R0, [0xF0]
  LD  R0, [0x08]
  LD  R1, [0x09]
  MOV R2, R0
  ADD R2, R1
  ST  R1, [0x08]
  ST  R2, [0x09]
  JMP fib_loop

fib_done:
  LDI R0, 10
  ST  R0, [0xF0]
  HALT

; Print unsigned byte in R0 as decimal
print_dec:
  ST  R0, [0x00]      ; remainder
  LDI R1, 0
  ST  R1, [0x01]      ; nonzero flag
  LDI R2, 0
pd_100:
  LD  R0, [0x00]
  CMPI R0, 100
  BCC pd_100_out
  LDI R3, 100
  SUB R0, R3
  ST  R0, [0x00]
  ADDI R2, 1
  JMP pd_100
pd_100_out:
  CMPI R2, 0
  BEQ pd_10_init
  LDI R0, 1
  ST  R0, [0x01]
  MOV R0, R2
  ADDI R0, '0'
  ST  R0, [0xF0]
pd_10_init:
  LDI R2, 0
pd_10:
  LD  R0, [0x00]
  CMPI R0, 10
  BCC pd_10_out
  LDI R3, 10
  SUB R0, R3
  ST  R0, [0x00]
  ADDI R2, 1
  JMP pd_10
pd_10_out:
  CMPI R2, 0
  BNE pd_10_emit
  LD  R0, [0x01]
  CMPI R0, 0
  BEQ pd_ones
pd_10_emit:
  MOV R0, R2
  ADDI R0, '0'
  ST  R0, [0xF0]
pd_ones:
  LD  R0, [0x00]
  ADDI R0, '0'
  ST  R0, [0xF0]
  RET
