; Print "hello aquarius\n" via TERM_OUT (0xF0) and halt.
  LDI R2, 0x00
  LDI R3, msg
loop:
  LDROM R0
  CMPI R0, 0
  BEQ done
  ST R0, [0xF0]
  ADDI R3, 1
  JMP loop
done:
  HALT

msg:
  .asciz "hello aquarius\n"
